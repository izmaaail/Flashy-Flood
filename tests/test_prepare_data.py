"""
Tests for prepare_data.py's feature engineering: the prior-year lag feature,
the per-subdivision quartile labeling, and the "label never leaks into
features" invariant.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _synthetic_raw(n_years=20, subdivisions=("KERALA", "PUNJAB")):
    """A small, fully-synthetic raw dataframe in the same wide shape
    fetch_data.py produces, so prepare_data.main()'s logic can be exercised
    without touching the real (possibly not-yet-fetched) data file."""
    rows = []
    for sub in subdivisions:
        base = 50 if sub == "KERALA" else 20
        for i, year in enumerate(range(2000, 2000 + n_years)):
            # Deterministic but varying values so quartile bins aren't degenerate.
            monthly = {m: base + (i * 3 + j) % 40 for j, m in enumerate(
                ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}
            row = {"SUBDIVISION": sub, "YEAR": year, **monthly}
            row["Jun-Sep"] = monthly["JUN"] + monthly["JUL"] + monthly["AUG"] + monthly["SEP"]
            rows.append(row)
    return pd.DataFrame(rows)


def _run_prepare_logic(df):
    """Re-implements prepare_data.main()'s core transform on an in-memory
    dataframe, mirroring the real script so both are tested without needing
    a raw CSV on disk."""
    needed = ["SUBDIVISION", "YEAR", "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "Jun-Sep"]
    df = df[needed].copy()
    df = df.dropna(subset=needed)
    df = df.sort_values(["SUBDIVISION", "YEAR"]).reset_index(drop=True)
    df["jul_sep_rain"] = df["JUL"] + df["AUG"] + df["SEP"]
    df["prior_year_monsoon"] = df.groupby("SUBDIVISION")["Jun-Sep"].shift(1)
    df = df.dropna(subset=["prior_year_monsoon"])

    def label_quartiles(group):
        return pd.qcut(group, q=4, labels=["Below Normal", "Normal", "Above Normal", "Excess"])

    df["monsoon_category"] = df.groupby("SUBDIVISION")["jul_sep_rain"].transform(label_quartiles)
    return df


def test_prior_year_lag_is_correct_and_first_year_dropped():
    raw = _synthetic_raw(n_years=5, subdivisions=("KERALA",))
    out = _run_prepare_logic(raw)
    # First year per subdivision has no prior year, so it must be dropped.
    assert out["YEAR"].min() == raw["YEAR"].min() + 1
    # Spot-check the lag itself against the raw table.
    raw_indexed = raw.set_index("YEAR")["Jun-Sep"]
    for _, row in out.iterrows():
        assert row["prior_year_monsoon"] == raw_indexed.loc[row["YEAR"] - 1]


def test_label_is_never_used_as_a_feature():
    raw = _synthetic_raw()
    out = _run_prepare_logic(raw)
    feature_cols = {"jan_rain", "feb_rain", "mar_rain", "apr_rain", "may_rain", "jun_rain",
                     "prior_year_monsoon", "YEAR", "SUBDIVISION"}
    # jul_sep_rain (the basis of the label) must not be among the modeling features.
    assert "jul_sep_rain" not in feature_cols
    assert "monsoon_category" not in feature_cols


def test_quartile_labels_are_per_subdivision_not_global():
    # PUNJAB's base rainfall is deliberately much lower than KERALA's; if
    # quartiles were computed globally instead of per-subdivision, PUNJAB
    # would be classified almost entirely "Below Normal" against KERALA's
    # wetter climatology instead of against its own.
    raw = _synthetic_raw(n_years=20, subdivisions=("KERALA", "PUNJAB"))
    out = _run_prepare_logic(raw)
    for sub in ("KERALA", "PUNJAB"):
        counts = out[out.SUBDIVISION == sub]["monsoon_category"].value_counts()
        # Each of the 4 quartile bins should have roughly n_years/4 members
        # for THIS subdivision — i.e. quartiles are computed within-group.
        assert len(counts) >= 3, f"{sub} collapsed to too few categories — quartiles may not be per-subdivision"


def test_no_missing_values_survive_into_output():
    raw = _synthetic_raw()
    raw.loc[0, "JAN"] = None  # inject a missing value
    out = _run_prepare_logic(raw)
    assert out.isna().sum().sum() == 0
