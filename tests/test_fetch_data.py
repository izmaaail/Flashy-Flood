"""
Tests for fetch_data.py's data-shaping logic. These deliberately do NOT hit
the network — they feed synthetic daily records through the same reshape
function fetch_data.py uses on real API output, so the pipeline's logic is
verified even in environments (like CI) with no internet access.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fetch_data import to_wide, MONTH_COLS, SUBDIVISIONS  # noqa: E402


def test_subdivision_count():
    assert len(SUBDIVISIONS) == 36, "Should cover all 36 IMD meteorological subdivisions"


def test_subdivision_coordinates_are_within_india_bbox():
    # Rough India bounding box, generous enough to allow island territories.
    for name, (lat, lon) in SUBDIVISIONS.items():
        assert 5.0 <= lat <= 36.0, f"{name} latitude {lat} looks wrong"
        assert 65.0 <= lon <= 98.0, f"{name} longitude {lon} looks wrong"


def test_to_wide_reshapes_full_year_correctly():
    long_df = pd.DataFrame([
        {"SUBDIVISION": "KERALA", "YEAR": 2020, "MONTH": m, "precip_mm": 10.0 * m}
        for m in range(1, 13)
    ])
    wide = to_wide(long_df)

    assert list(wide.columns) == ["SUBDIVISION", "YEAR"] + MONTH_COLS + ["Jun-Sep"]
    row = wide.iloc[0]
    assert row["SUBDIVISION"] == "KERALA"
    assert row["YEAR"] == 2020
    assert row["JAN"] == 10.0
    assert row["DEC"] == 120.0
    # Jun-Sep = 60 + 70 + 80 + 90
    assert row["Jun-Sep"] == 300.0


def test_to_wide_handles_a_partial_current_year():
    # Only Jan-Jun present, as would happen for the current in-progress year.
    long_df = pd.DataFrame([
        {"SUBDIVISION": "KERALA", "YEAR": 2026, "MONTH": m, "precip_mm": 5.0}
        for m in range(1, 7)
    ])
    wide = to_wide(long_df)
    row = wide.iloc[0]
    assert pd.isna(row["JUL"])
    # Jun-Sep requires all four months (min_count=4); with JUL/AUG/SEP missing
    # this must come out NaN rather than silently summing a partial season.
    assert pd.isna(row["Jun-Sep"])


def test_to_wide_multiple_subdivisions_do_not_bleed_into_each_other():
    long_df = pd.DataFrame(
        [{"SUBDIVISION": "KERALA", "YEAR": 2020, "MONTH": m, "precip_mm": 1.0} for m in range(1, 13)]
        + [{"SUBDIVISION": "PUNJAB", "YEAR": 2020, "MONTH": m, "precip_mm": 2.0} for m in range(1, 13)]
    )
    wide = to_wide(long_df)
    assert len(wide) == 2
    kerala = wide[wide.SUBDIVISION == "KERALA"].iloc[0]
    punjab = wide[wide.SUBDIVISION == "PUNJAB"].iloc[0]
    assert kerala["JAN"] == 1.0
    assert punjab["JAN"] == 2.0
