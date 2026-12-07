"""
nowcast.py — assembling "conditions right now" for a village.

The trained model needs the same feature row at serving time that it saw at
training time. This module builds that row from three possible sources, in
priority order, and always reports which one it used:

  1. IoT SENSORS   — fresh readings from the village itself, where they exist.
                     These override everything else for the quantity they
                     measure (see iot_store.py).
  2. LIVE FEED     — Open-Meteo forecast API with past_days, giving the last
                     7 days of hourly rainfall and soil moisture plus the
                     coming 48 hours of forecast rainfall. Free, no key.
  3. REPLAY        — the historical file already on disk, positioned at a
                     chosen timestamp.

Mode 3 is not a fallback of convenience — it is the mode the demo runs in
when the venue wifi is down, and it is also how you replay a real past event
(say, the Teesta valley flood of October 2023) and watch what the system
would have said in the hours beforehand. A warning system you cannot replay
against a known event is a warning system nobody should believe.

The forecast rainfall in mode 2 is used ONLY by the risk index as a separate,
clearly-labelled numerical-weather-prediction input. It is never fed to the
classifier, which was trained on antecedent conditions alone; mixing a
forecast into a model that never saw one during training would be exactly
the kind of silent mismatch that makes a system fail when it matters.
"""
import datetime as dt
from typing import Optional

import pandas as pd

try:
    import requests
except ImportError:  # requests is optional at serve time if you only replay
    requests = None

from common import PROCESSED_DIR, RAW_DIR
from hill_sites import Site
from prepare_flash import rolling_rain_features

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_PATH = RAW_DIR / "hilly_hourly.csv.gz"

_REPLAY_CACHE = {}


# --------------------------------------------------------------------------

def fetch_live_hourly(site: Site, timeout: float = 20.0) -> pd.DataFrame:
    """Last 7 days of observations + next 48 hours of forecast, hourly."""
    if requests is None:
        raise RuntimeError("the requests package is not installed; replay mode only")
    params = {
        "latitude": site.lat, "longitude": site.lon,
        "hourly": "precipitation,soil_moisture_0_to_7cm,soil_moisture_7_to_28cm,temperature_2m",
        "past_days": 7, "forecast_days": 2, "timezone": "Asia/Kolkata",
    }
    payload = requests.get(FORECAST_URL, params=params, timeout=timeout).json()
    h = payload["hourly"]
    return pd.DataFrame({
        "time": pd.to_datetime(h["time"]),
        "precip_mm": h["precipitation"],
        "soil_0_7": h["soil_moisture_0_to_7cm"],
        "soil_7_28": h["soil_moisture_7_to_28cm"],
        "temp_c": h["temperature_2m"],
    })


def load_replay_hourly(site_id: str) -> pd.DataFrame:
    """Historical hourly record for one village, cached after first read."""
    if site_id in _REPLAY_CACHE:
        return _REPLAY_CACHE[site_id]
    if not HOURLY_PATH.exists():
        raise FileNotFoundError(
            f"{HOURLY_PATH} not found — run `python src/fetch_hilly.py` first.")
    df = pd.read_csv(HOURLY_PATH, parse_dates=["time"])
    for sid, g in df.groupby("site_id"):
        _REPLAY_CACHE[sid] = g.drop(columns=["site_id"]).reset_index(drop=True)
    return _REPLAY_CACHE[site_id]


# --------------------------------------------------------------------------

def features_at(hourly: pd.DataFrame, at_time: pd.Timestamp,
                site_reference: dict) -> dict:
    """Build the model's feature row for one village at one instant.

    Only rows at or before `at_time` are used, which is what makes this
    honest: the same function running on a live feed cannot accidentally see
    the forecast rows sitting further down the same dataframe.
    """
    df = hourly.sort_values("time").set_index("time")
    past = df.loc[:at_time]
    if len(past) < 73:
        raise ValueError(f"need at least 73 hours of history before {at_time}, "
                         f"have {len(past)}")

    rain = rolling_rain_features(past["precip_mm"].astype(float)).iloc[-1]
    soil_now = float(past["soil_0_7"].iloc[-1])
    soil_24h_ago = float(past["soil_0_7"].iloc[-25])

    soil_ref = site_reference.get("soil_reference")
    if soil_ref:
        import numpy as np
        wetness = float(np.interp(soil_now, soil_ref,
                                  np.linspace(0, 100, len(soil_ref)),
                                  left=0.0, right=100.0))
    else:
        wetness = float("nan")

    return {
        "rain_3h": float(rain["rain_3h"]), "rain_6h": float(rain["rain_6h"]),
        "rain_12h": float(rain["rain_12h"]), "rain_24h": float(rain["rain_24h"]),
        "rain_72h": float(rain["rain_72h"]), "api_mm": float(rain["api_mm"]),
        "soil_0_7": soil_now,
        "soil_7_28": float(past["soil_7_28"].iloc[-1]),
        "soil_0_7_delta_24h": soil_now - soil_24h_ago,
        "soil_wetness_pct": wetness,
        "slope_deg": site_reference["slope_deg"],
        "relief_m": site_reference["relief_m"],
        "upslope_drop_m": site_reference["upslope_drop_m"],
        "elevation_m": site_reference["elevation_m"],
        "hist_flood_pct": site_reference.get("hist_flood_pct"),
        "month": int(at_time.month), "hour_of_day": int(at_time.hour),
        "temp_c": float(past["temp_c"].iloc[-1]),
    }


def forecast_rain_next_24h(hourly: pd.DataFrame, at_time: pd.Timestamp) -> Optional[float]:
    """Total forecast rainfall in the 24 hours after `at_time`, if the frame
    extends that far. Reported alongside the model output as a separate NWP
    input — never fed into the classifier."""
    df = hourly.sort_values("time").set_index("time")
    future = df.loc[at_time + pd.Timedelta(hours=1): at_time + pd.Timedelta(hours=24)]
    if future.empty:
        return None
    return round(float(future["precip_mm"].sum()), 1)


def apply_sensor_overrides(features: dict, sensor_values: dict) -> dict:
    """Let fresh village sensors win over the gridded estimate.

    A tipping-bucket gauge reporting 48 mm in the last hour is worth more
    than a 9 km grid cell's opinion, so its reading is added into the short
    accumulations; a local soil probe replaces the modelled soil moisture
    outright. Every field replaced is listed in `sources` so the response
    can show the operator what came from where.
    """
    out = dict(features)
    sources = {}
    if "rain_gauge" in sensor_values:
        observed = float(sensor_values["rain_gauge"])
        for key, hours in (("rain_3h", 3), ("rain_6h", 6), ("rain_12h", 12),
                           ("rain_24h", 24), ("rain_72h", 72)):
            # The gauge reports since its last transmission, so it informs the
            # shortest windows directly and is carried into the longer ones.
            out[key] = max(out.get(key) or 0.0, observed) if hours <= 6 else \
                (out.get(key) or 0.0) + observed
            sources[key] = "iot_rain_gauge"
    if "soil_moisture" in sensor_values:
        out["soil_0_7"] = float(sensor_values["soil_moisture"])
        sources["soil_0_7"] = "iot_soil_probe"
    return out, sources
