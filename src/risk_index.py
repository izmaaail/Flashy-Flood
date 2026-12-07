"""
risk_index.py — turning a probability into a warning somebody can act on.

The classifier in train_flash.py answers one narrow question: how likely is
a flash-flood-triggering rainfall burst here in the next 24 hours. That is
not yet a warning. Two villages with the same rainfall probability are not
equally at risk if one sits on a 5-degree slope above a wide valley floor
and the other sits in a ravine under 1200 m of relief on already-saturated
ground.

So the composite risk score below combines the learned probability with the
three standing vulnerability factors the problem statement names. It is
deliberately a TRANSPARENT WEIGHTED INDEX, not a second ML model:

  * The weights are written down here, in the open, and a district officer
    can argue with them. A second black box would not survive that
    conversation, and would have nothing to train on — we have no per-village
    flood-impact labels, which is exactly why the honest thing is a documented
    index rather than a model pretending to have learned these weights.
  * Everything the index uses is separately reported in the API response, so
    a user can see whether a Warning is being driven by rain, by saturated
    soil, or by terrain, instead of being handed a number.

Everything here is a pure function. The tests call these directly.
"""
import math
from typing import Optional

from common import warning_level

# Weights of the composite score. They sum to 1.0.
W_HAZARD = 0.60      # learned probability of a triggering rainfall burst
W_SOIL = 0.20        # how saturated the ground already is
W_TERRAIN = 0.12     # slope and relief: how violently runoff concentrates
W_HISTORY = 0.08     # district's observed historical flood exposure

# Normalisation ceilings — above these, the factor is simply "maxed out".
SLOPE_CEILING_DEG = 30.0
RELIEF_CEILING_M = 1500.0
HIST_FLOOD_CEILING_PCT = 10.0

# Kirpich time-of-concentration over the 2 km DEM window used in fetch_hilly.
KIRPICH_LENGTH_M = 2000.0


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def hazard_factor(probability: float, operating_threshold: float) -> float:
    """Model probability rescaled so the operating threshold sits at 0.5.

    Raw probabilities for a rare event are small numbers (0.02, 0.15) that
    mean nothing to a reader. Anchoring the scale to the threshold the model
    was actually tuned to means "0.5 here" has an operational meaning: this
    is the point at which the system would issue a warning.
    """
    if operating_threshold <= 0:
        return _clip01(probability)
    return _clip01(probability / (2.0 * operating_threshold))


def terrain_factor(slope_deg: float, relief_m: float) -> float:
    """Standing geomorphic susceptibility, 0-1. Slope dominates; relief is
    the secondary term (how much catchment sits above the village)."""
    slope = _clip01(slope_deg / SLOPE_CEILING_DEG)
    relief = _clip01(relief_m / RELIEF_CEILING_M)
    return 0.6 * slope + 0.4 * relief


def response_time_minutes(slope_deg: float, length_m: float = KIRPICH_LENGTH_M) -> float:
    """Indicative hillslope response time (Kirpich, 1940).

    tc = 0.0195 * L^0.77 * S^-0.385, L in metres, S the slope as a gradient.
    This is the rough time between rain hitting the upper catchment and the
    water arriving at the village. It is an order-of-magnitude figure from a
    DEM window, not a calibrated catchment model — but it makes the central
    operational point concrete: on a steep hillslope the response is tens of
    minutes, so a warning issued when the water is already rising is not a
    warning. The lead time has to come from the rainfall forecast, which is
    what the 24-hour model horizon is for.
    """
    slope = max(math.tan(math.radians(max(slope_deg, 0.1))), 0.001)
    return 0.0195 * (length_m ** 0.77) * (slope ** -0.385)


def compute_risk(
    probability: float,
    operating_threshold: float,
    soil_wetness_pct: float,
    slope_deg: float,
    relief_m: float,
    hist_flood_pct: Optional[float],
) -> dict:
    """Composite 0-100 hyper-local flash-flood risk for one village, now.

    Returns the score, the warning level, the recommended action, and every
    component that went into it — so the number is auditable rather than
    merely produced.
    """
    h = hazard_factor(probability, operating_threshold)
    s = _clip01((soil_wetness_pct or 0.0) / 100.0)
    t = terrain_factor(slope_deg, relief_m)
    hist = _clip01((hist_flood_pct or 0.0) / HIST_FLOOD_CEILING_PCT)

    score = 100.0 * (W_HAZARD * h + W_SOIL * s + W_TERRAIN * t + W_HISTORY * hist)
    score = round(min(score, 100.0), 1)
    level, colour, action = warning_level(score)

    return {
        "risk_score": score,
        "warning_level": level,
        "colour": colour,
        "recommended_action": action,
        "components": {
            "rainfall_hazard": round(h, 3),
            "soil_saturation": round(s, 3),
            "terrain_susceptibility": round(t, 3),
            "historical_exposure": round(hist, 3),
        },
        "weights": {
            "rainfall_hazard": W_HAZARD,
            "soil_saturation": W_SOIL,
            "terrain_susceptibility": W_TERRAIN,
            "historical_exposure": W_HISTORY,
        },
        "dominant_driver": max(
            [("rainfall", W_HAZARD * h), ("soil saturation", W_SOIL * s),
             ("terrain", W_TERRAIN * t), ("historical exposure", W_HISTORY * hist)],
            key=lambda kv: kv[1])[0],
        "hillslope_response_time_min": round(response_time_minutes(slope_deg), 1),
    }
