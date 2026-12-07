"""
Tests for risk_index.py — the layer that turns a probability into an action.

These matter more than they look. The index is the part a district officer
actually reads, so its behaviour has to be pinned down: monotone in every
input, anchored at the operating threshold, and never silently producing a
Normal when the model is screaming.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import warning_level  # noqa: E402
from risk_index import (compute_risk, hazard_factor, response_time_minutes,  # noqa: E402
                        terrain_factor)


def test_hazard_factor_puts_the_operating_threshold_at_a_half():
    # The whole point of the rescaling: "0.5" must mean "this is the point at
    # which the system would issue a warning", whatever the raw probability is.
    assert hazard_factor(0.10, 0.10) == 0.5
    assert hazard_factor(0.02, 0.02) == 0.5
    assert hazard_factor(0.0, 0.10) == 0.0
    assert hazard_factor(0.95, 0.10) == 1.0  # clipped, never above 1


def test_hazard_factor_is_monotone():
    thr = 0.08
    values = [hazard_factor(p, thr) for p in (0.0, 0.01, 0.04, 0.08, 0.12)]
    assert values == sorted(values)


def test_terrain_factor_ranks_a_ravine_above_a_valley_floor():
    gentle = terrain_factor(slope_deg=2.0, relief_m=60.0)
    steep = terrain_factor(slope_deg=28.0, relief_m=1400.0)
    assert 0.0 <= gentle < steep <= 1.0


def test_terrain_factor_saturates_rather_than_exploding():
    assert terrain_factor(90.0, 9000.0) == 1.0


def test_response_time_falls_as_slope_rises():
    # Steeper hillslope, faster arrival — the physical sanity check.
    assert response_time_minutes(30.0) < response_time_minutes(5.0)
    # And on a steep hill it is tens of minutes, not hours: the fact that
    # motivates the whole 24-hour forecast horizon.
    assert response_time_minutes(30.0) < 60.0


def test_warning_ladder_is_ordered_and_covers_the_whole_range():
    assert warning_level(0)[0] == "Normal"
    assert warning_level(30)[0] == "Watch"
    assert warning_level(60)[0] == "Alert"
    assert warning_level(90)[0] == "Warning"
    for score in range(0, 101, 7):
        level, colour, action = warning_level(score)
        assert level and colour.startswith("#") and action


def test_compute_risk_is_bounded_and_reports_its_own_arithmetic():
    out = compute_risk(probability=0.25, operating_threshold=0.1,
                       soil_wetness_pct=90, slope_deg=25, relief_m=1200,
                       hist_flood_pct=6.0)
    assert 0 <= out["risk_score"] <= 100
    # The score must be reconstructible from the components and weights it
    # publishes — if it isn't, the "auditable, not just produced" claim is a lie.
    recomputed = 100 * sum(out["components"][k] * out["weights"][k] for k in out["weights"])
    assert abs(recomputed - out["risk_score"]) < 0.15


def test_compute_risk_rises_with_saturation_all_else_equal():
    dry = compute_risk(0.1, 0.1, 10, 20, 800, 3.0)["risk_score"]
    wet = compute_risk(0.1, 0.1, 95, 20, 800, 3.0)["risk_score"]
    assert wet > dry


def test_missing_historical_layer_does_not_crash_or_inflate():
    known = compute_risk(0.1, 0.1, 50, 20, 800, 8.0)["risk_score"]
    unknown = compute_risk(0.1, 0.1, 50, 20, 800, None)["risk_score"]
    # A village with no inventory match must not be treated as high-exposure.
    assert unknown < known
