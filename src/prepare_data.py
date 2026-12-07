"""
prepare_data.py — Varun ML pipeline, stage 1: data preparation

Source data (real, not synthetic):
  data/raw/rainfall_india.csv
    36 IMD meteorological subdivisions x 1991-present, monthly rainfall (mm),
    produced by running `python src/fetch_data.py`.
    Source: Open-Meteo Historical Weather API, serving ECMWF ERA5
    reanalysis (open-meteo.com) — free, current, updated continuously.
    See src/fetch_data.py for why this replaced the original 1901-2015
    static file, and outputs/model_card.md for the data-provenance
    trade-offs (gridded reanalysis vs. IMD's own rain-gauge network).

Task framing (read this before trusting the numbers):
  We forecast each subdivision-year's LATE-MONSOON rainfall (Jul+Aug+Sep),
  classified into a category relative to that subdivision's own historical
  climatology, USING ONLY DATA AVAILABLE BY 1 JULY: that year's Jan-Jun
  rainfall, plus the prior year's full monsoon total as a lag feature.

  Why Jan-Jun and not Jan-May: we tested both. Pre-monsoon-only rainfall
  (Jan-May) correlates weakly with the monsoon that follows it (r=0.42 with
  Jun-Sep) — a genuine, well-documented limitation in Indian meteorology,
  not a bug here. Once June (monsoon onset) is included, the correlation
  with the remaining season (Jul-Sep) jumps to r=0.78 — June's onset
  behaviour is a much stronger signal for how the rest of the season plays
  out. This mirrors how real operational forecasters issue an updated
  mid-season outlook once onset data is in, rather than trying to call the
  whole season from January.

  The label (Jul-Sep category) is never used as a feature; only Jan-Jun of
  the SAME year and Jun-Sep of the PRIOR year are.
"""
import pandas as pd

from common import PROCESSED_DIR, RAW_DIR, split_year

RAW_PATH = RAW_DIR / "rainfall_india.csv"
OUT_PATH = PROCESSED_DIR / "monsoon_features.csv"


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_PATH)
    df.columns = [c.strip() for c in df.columns]
    df["SUBDIVISION"] = df["SUBDIVISION"].str.strip()

    needed = ["SUBDIVISION", "YEAR", "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "Jun-Sep"]
    df = df[needed].copy()

    before = len(df)
    incomplete = df[df[needed].isna().any(axis=1)]
    df = df.dropna(subset=needed)
    dropped = before - len(df)
    # Report what was ACTUALLY dropped rather than a hardcoded story. In
    # practice this is the current, still-in-progress calendar year, whose
    # Jul-Sep months have not happened yet.
    if dropped:
        years = sorted(incomplete["YEAR"].unique())
        span = f"{years[0]}" if len(years) == 1 else f"{years[0]}-{years[-1]}"
        print(f"Dropped {dropped}/{before} rows ({dropped/before:.1%}) with incomplete monthly "
              f"records — years {span}, i.e. the calendar year still in progress at fetch time.")
    else:
        print(f"No incomplete rows to drop ({before} subdivision-years, all 12 months present).")

    df = df.sort_values(["SUBDIVISION", "YEAR"]).reset_index(drop=True)
    df["jul_sep_rain"] = df["JUL"] + df["AUG"] + df["SEP"]

    # Lag feature: prior year's full monsoon (Jun-Sep) total for the same subdivision.
    df["prior_year_monsoon"] = df.groupby("SUBDIVISION")["Jun-Sep"].shift(1)
    before_lag = len(df)
    df = df.dropna(subset=["prior_year_monsoon"])
    print(f"Dropped {before_lag - len(df)} additional rows with no prior-year record "
          f"(first year on record for each subdivision).")

    # Label: this year's Jul-Sep rainfall, binned into subdivision-specific quartiles
    # of that subdivision's own historical (full-record) Jul-Sep distribution —
    # mirroring IMD's own deficient/normal/excess framing rather than a single
    # global threshold that would ignore regional climate differences.
    # IMPORTANT: the quartile cut points are fitted on TRAINING years only and
    # then applied to every year. Fitting them on the full record would let the
    # held-out years help define their own labels — a quiet leak that makes the
    # evaluation look better than it is. train_model.py imports the same split
    # rule from common.py, so the two can never drift apart.
    first_test_year = split_year(df["YEAR"].unique())
    print(f"Quartile cut points fitted on training years only "
          f"({df.YEAR.min()}-{first_test_year - 1}); {first_test_year}+ is held out.")

    def label_with_train_edges(group: pd.DataFrame) -> pd.Series:
        train_values = group.loc[group["YEAR"] < first_test_year, "jul_sep_rain"]
        edges = train_values.quantile([0.25, 0.50, 0.75]).tolist()
        bins = [-float("inf")] + edges + [float("inf")]
        return pd.cut(group["jul_sep_rain"], bins=bins,
                      labels=["Below Normal", "Normal", "Above Normal", "Excess"])

    df["monsoon_category"] = (df.groupby("SUBDIVISION", group_keys=False)
                                .apply(label_with_train_edges))

    df = df.rename(columns={
        "JAN": "jan_rain", "FEB": "feb_rain", "MAR": "mar_rain",
        "APR": "apr_rain", "MAY": "may_rain", "JUN": "jun_rain",
    })

    out_cols = ["SUBDIVISION", "YEAR", "jan_rain", "feb_rain", "mar_rain", "apr_rain", "may_rain",
                "jun_rain", "prior_year_monsoon", "monsoon_category"]
    df[out_cols].to_csv(OUT_PATH, index=False)
    print(f"\nWrote {len(df)} rows x {len(out_cols)} columns to {OUT_PATH}")
    print("\nClass balance:")
    print(df["monsoon_category"].value_counts())
    print("\nNote: this will NOT be exactly 25/25/25/25. The cut points come from the "
          "training years, so any wetting or drying trend since then shows up as an "
          "imbalance in the held-out years. That imbalance is a real signal about the "
          "climate record, not a bug to be normalised away.")


if __name__ == "__main__":
    main()
