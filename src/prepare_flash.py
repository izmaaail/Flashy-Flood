"""
prepare_flash.py — flash-flood pipeline, stage 1: features and labels.

WHAT WE ARE ACTUALLY PREDICTING (read this before trusting any number)

There is no free, public, per-village register of observed flash floods in
the Indian hills with timestamps. Pretending otherwise — inventing labels
and reporting 95% accuracy against them — is the single easiest way to make
this project look good and be worthless.

So the target here is an explicitly-named *hazard proxy*:

    EVENT = within the next 24 hours, this village records a 6-hour
            rainfall burst above its own local flash-flood triggering
            threshold.

The threshold is per-village (the 99.5th percentile of that village's own
6-hour rainfall over the TRAINING years only, floored at 20 mm/6 h). It is
local by construction: 40 mm in six hours is an ordinary afternoon in Sohra
and a serious event in Leh, and a single national threshold would be wrong
in both places.

Short-duration, high-intensity rainfall on an already-wet, steep catchment
is the accepted meteorological trigger for flash floods in hill terrain, so
this proxy is defensible — but it is a *hazard* label, not an *impact*
label. The model tells you conditions are lining up for a flash flood; it
does not tell you a flash flood was observed. Wherever a state agency can
supply a real incident register (SDRF call-out logs, NDRF deployment
records, district disaster office reports), it drops straight into this
same pipeline as a better label column, and everything downstream is
unchanged. That is the intended upgrade path, and it is written down here
rather than glossed over.

FEATURES — all strictly observable at issue time, none from the future:

  Rainfall      rain_3h / 6h / 12h / 24h / 72h ending now; api_mm, a
                decay-weighted antecedent precipitation index (~3-day
                half-life) standing in for how much water the catchment is
                already carrying.
  Soil          soil_0_7, soil_7_28 (m3/m3) now; soil_0_7_delta_24h, the
                24-hour change; soil_wetness_pct, where today's near-surface
                soil sits in this village's own training-period distribution.
                A saturated hillside converts rain to runoff almost
                immediately — this is why the same 50 mm produces a flood in
                September and not in April.
  Terrain       slope_deg, relief_m, upslope_drop_m, elevation_m (static per
                village, from the DEM).
  History       hist_flood_pct, the district's satellite-observed historical
                flooded-area share from the India Flood Inventory.
  Seasonality   month, hour_of_day.

Issue times are sampled every 3 hours, which is a realistic warning cadence
and cuts the hour-to-hour autocorrelation that would otherwise inflate the
apparent sample size.

Run:  python src/prepare_flash.py
"""
import json

import numpy as np
import pandas as pd

from common import MODELS_DIR, PROCESSED_DIR, RAW_DIR, split_year
from hill_sites import SITES

HOURLY_PATH = RAW_DIR / "hilly_hourly.csv.gz"
TERRAIN_PATH = RAW_DIR / "site_terrain.csv"
FLOOD_INVENTORY_PATH = RAW_DIR / "district_flooded_area.csv"

OUT_PATH = PROCESSED_DIR / "flash_features.csv.gz"
REFERENCE_PATH = MODELS_DIR / "flash_reference.json"

TRIGGER_QUANTILE = 0.995    # per-village 6-hour rainfall percentile
TRIGGER_FLOOR_MM = 20.0     # no village gets a threshold below this
LEAD_HOURS = 24             # warning horizon
ISSUE_EVERY_HOURS = 3       # how often a warning would be issued
API_HALFLIFE_HOURS = 72     # antecedent precipitation index decay


# --------------------------------------------------------------------------
# Feature engineering — pure functions so the tests exercise the real code
# --------------------------------------------------------------------------

def rolling_rain_features(precip: pd.Series) -> pd.DataFrame:
    """Backward-looking rainfall accumulations ending at each hour."""
    out = pd.DataFrame(index=precip.index)
    for hours in (3, 6, 12, 24, 72):
        out[f"rain_{hours}h"] = precip.rolling(hours, min_periods=hours).sum()
    # Decay-weighted antecedent precipitation index: recent rain counts most,
    # older rain still counts a bit, expressed as an equivalent daily depth.
    out["api_mm"] = precip.ewm(halflife=API_HALFLIFE_HOURS, adjust=False).mean() * 24.0
    return out


def forward_max_burst(precip: pd.Series, burst_hours: int = 6,
                      lead_hours: int = LEAD_HOURS) -> pd.Series:
    """Heaviest `burst_hours` rainfall occurring in the NEXT `lead_hours`.

    At time t this is the maximum of the 6-hour rolling sum over the window
    (t, t+lead_hours]. Strictly future — used only to build the label, never
    as a feature.
    """
    burst = precip.rolling(burst_hours, min_periods=burst_hours).sum()
    return burst.rolling(lead_hours, min_periods=1).max().shift(-lead_hours)


def trigger_threshold(burst_series: pd.Series,
                      quantile: float = TRIGGER_QUANTILE,
                      floor_mm: float = TRIGGER_FLOOR_MM) -> float:
    """Village-specific flash-flood triggering rainfall, in mm per 6 hours."""
    q = burst_series.quantile(quantile)
    if not np.isfinite(q):
        return floor_mm
    return float(max(q, floor_mm))


def build_site_frame(site_hourly: pd.DataFrame, train_end_exclusive: int) -> pd.DataFrame:
    """Full feature + label table for ONE village.

    `train_end_exclusive` is the first test year: every fitted quantity
    (the trigger threshold, the soil-wetness reference distribution) is
    computed on rows strictly before it, so nothing from the evaluation
    period leaks into the definition of the features or the target.
    """
    df = site_hourly.sort_values("time").set_index("time")
    precip = df["precip_mm"].astype(float)

    feats = rolling_rain_features(precip)
    feats["soil_0_7"] = df["soil_0_7"].astype(float)
    feats["soil_7_28"] = df["soil_7_28"].astype(float)
    feats["soil_0_7_delta_24h"] = feats["soil_0_7"] - feats["soil_0_7"].shift(24)
    feats["temp_c"] = df["temp_c"].astype(float)

    # Soil wetness expressed against the village's own TRAINING-period
    # climatology, so "wet for here" means the same thing everywhere.
    train_mask = feats.index.year < train_end_exclusive
    train_soil = feats.loc[train_mask, "soil_0_7"].dropna()
    soil_ref = train_soil.quantile(np.linspace(0, 1, 101)).values if len(train_soil) else None
    if soil_ref is not None:
        feats["soil_wetness_pct"] = np.interp(
            feats["soil_0_7"], soil_ref, np.linspace(0, 100, 101),
            left=0.0, right=100.0)
    else:
        feats["soil_wetness_pct"] = np.nan

    # Label
    burst = precip.rolling(6, min_periods=6).sum()
    threshold = trigger_threshold(burst[train_mask])
    feats["future_max_burst_6h"] = forward_max_burst(precip)
    feats["event"] = (feats["future_max_burst_6h"] >= threshold).astype("Int64")
    feats.loc[feats["future_max_burst_6h"].isna(), "event"] = pd.NA

    feats["month"] = feats.index.month
    feats["hour_of_day"] = feats.index.hour
    feats["year"] = feats.index.year

    feats = feats[feats.index.hour % ISSUE_EVERY_HOURS == 0]
    feats = feats.reset_index().rename(columns={"index": "time"})
    feats.attrs["trigger_mm_6h"] = threshold
    feats.attrs["soil_reference"] = soil_ref.tolist() if soil_ref is not None else None
    return feats


def load_historical_flood_exposure() -> dict:
    """District -> corrected historical flooded-area percentage.

    India Flood Inventory (Saharia et al., Nat Hazards 108, 619-633, 2021):
    satellite-derived flood extent per district, permanent water removed.
    Real, peer-reviewed, and the only genuinely national historical flood
    layer available without a licence.
    """
    inv = pd.read_csv(FLOOD_INVENTORY_PATH)
    inv["key"] = inv["Dist_Name"].str.strip().str.upper()
    col = ("Corrected_Percent_Flooded_Area" if "Corrected_Percent_Flooded_Area" in inv.columns
           else "Percent_Flooded_Area")
    return inv.groupby("key")[col].mean().to_dict()


# --------------------------------------------------------------------------

def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not HOURLY_PATH.exists():
        raise SystemExit(f"{HOURLY_PATH} not found — run `python src/fetch_hilly.py` first.")

    print(f"Loading hourly multi-source records from {HOURLY_PATH.name}...")
    hourly = pd.read_csv(HOURLY_PATH, parse_dates=["time"])
    terrain = pd.read_csv(TERRAIN_PATH).set_index("site_id")
    flood_by_district = load_historical_flood_exposure()

    first_test_year = split_year(hourly["time"].dt.year.unique())
    print(f"Train/test boundary: {first_test_year} "
          f"(thresholds and soil references fitted on {hourly['time'].dt.year.min()}-"
          f"{first_test_year - 1} only)\n")

    frames, reference = [], {}
    matched_districts, unmatched = 0, []
    for site_id, group in hourly.groupby("site_id", sort=False):
        if site_id not in SITES or site_id not in terrain.index:
            print(f"  skipping {site_id}: no terrain or registry entry")
            continue
        site = SITES[site_id]
        t = terrain.loc[site_id]

        feats = build_site_frame(group, first_test_year)
        feats.insert(0, "site_id", site_id)

        for col in ("slope_deg", "relief_m", "upslope_drop_m", "elevation_m"):
            feats[col] = float(t[col])

        hist = flood_by_district.get(site.district.strip().upper())
        if hist is not None:
            matched_districts += 1
        else:
            unmatched.append(f"{site.district} ({site.state})")
        feats["hist_flood_pct"] = float(hist) if hist is not None else np.nan

        reference[site_id] = {
            "trigger_mm_6h": round(feats.attrs["trigger_mm_6h"], 2),
            "soil_reference": feats.attrs["soil_reference"],
            "hist_flood_pct": (round(float(hist), 4) if hist is not None else None),
            "slope_deg": float(t["slope_deg"]),
            "relief_m": float(t["relief_m"]),
            "upslope_drop_m": float(t["upslope_drop_m"]),
            "elevation_m": float(t["elevation_m"]),
        }
        frames.append(feats)
        print(f"  {site.name:<20} trigger {feats.attrs['trigger_mm_6h']:6.1f} mm/6h   "
              f"slope {float(t['slope_deg']):5.1f}deg   "
              f"events {int(feats['event'].sum()):5d}/{feats['event'].notna().sum():6d}")

    df = pd.concat(frames, ignore_index=True)
    before = len(df)
    df = df.dropna(subset=["rain_72h", "soil_0_7", "event"])
    print(f"\nDropped {before - len(df):,} of {before:,} issue times that fall inside the "
          f"72-hour warm-up window at the start of each village's record, or inside the "
          f"final {LEAD_HOURS}-hour window where the outcome is not yet known.")

    df["event"] = df["event"].astype(int)
    df.to_csv(OUT_PATH, index=False, compression="gzip")
    with open(REFERENCE_PATH, "w") as f:
        json.dump({
            "first_test_year": int(first_test_year),
            "lead_hours": LEAD_HOURS,
            "trigger_quantile": TRIGGER_QUANTILE,
            "trigger_floor_mm": TRIGGER_FLOOR_MM,
            "sites": reference,
        }, f, indent=2)

    base_rate = df["event"].mean()
    print(f"\nWrote {len(df):,} issue times x {df.shape[1]} columns to {OUT_PATH}")
    print(f"Historical flood exposure matched for {matched_districts}/{len(reference)} districts.")
    if unmatched:
        print(f"  No inventory entry for: {', '.join(sorted(set(unmatched)))}.")
        print("  These keep a missing value rather than a guessed one. The 2021 inventory "
              "predates several district reorganisations (Sikkim's North/East/South/West "
              "became Mangan/Gangtok/Namchi/Gyalshing), and mapping an old name onto a new "
              "one by eye would put a number in the model that nobody can verify. The "
              "gradient-boosting model handles the missing value natively, and the risk "
              "index treats it as zero known exposure rather than as low risk.")
    print(f"Event base rate: {base_rate:.3%} "
          f"({int(df['event'].sum()):,} positive of {len(df):,}) — this is the number any "
          f"accuracy figure has to be compared against, not 50%.")
    print(f"Saved per-village thresholds and soil references to {REFERENCE_PATH}")
    print("\nNext: python src/train_flash.py")


if __name__ == "__main__":
    main()
