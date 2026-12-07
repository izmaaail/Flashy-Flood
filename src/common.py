"""
common.py — shared constants and the one split rule the whole repo obeys.

Why this file exists: both the labelling step and the training step need to
agree on where the train/test boundary falls. If they disagree — if labels
or thresholds are fitted on the full record while the model is evaluated on
a held-out tail — the evaluation is quietly optimistic, because information
from the test years has already leaked into the definition of the target.
That is the single most common way an honest-looking ML project overstates
itself, so the split rule lives in one place and is imported by everything.
"""
from pathlib import Path
from typing import Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Fraction of calendar years held out as the test set, most recent first.
TEST_FRACTION_OF_YEARS = 0.25

# Warning ladder used by the risk index and the API. Thresholds are on the
# 0-100 composite risk score (see src/risk_index.py).
WARNING_LEVELS = [
    (0, "Normal", "#2e7d5b", "No action. Routine monitoring."),
    (25, "Watch", "#b8860b", "Catchment primed. Brief ward volunteers; check drain and nala blockages."),
    (50, "Alert", "#d2691e", "Pre-position NDRF/SDRF teams. Warn riverside and nala-side households. "
                             "Restrict night movement on hill roads."),
    (75, "Warning", "#c0392b", "Evacuate low-lying and nala-adjacent households to the designated "
                               "relief point. Close vulnerable road stretches. Continuous monitoring."),
]


def split_year(years: Iterable[int], test_frac: float = TEST_FRACTION_OF_YEARS) -> int:
    """First year of the held-out test period.

    Years strictly before this are training years; this year and later are
    test years. Computed from whatever range the data actually covers, so
    nothing hardcodes a calendar year that goes stale on the next refetch.
    """
    uniq: List[int] = sorted({int(y) for y in years})
    if not uniq:
        raise ValueError("no years supplied")
    n_test = max(1, round(len(uniq) * test_frac))
    n_test = min(n_test, len(uniq) - 1) if len(uniq) > 1 else n_test
    return uniq[-n_test]


def warning_level(risk_score: float):
    """Map a 0-100 composite risk score to (level_name, colour, action)."""
    level, colour, action = WARNING_LEVELS[0][1], WARNING_LEVELS[0][2], WARNING_LEVELS[0][3]
    for threshold, name, col, act in WARNING_LEVELS:
        if risk_score >= threshold:
            level, colour, action = name, col, act
    return level, colour, action
