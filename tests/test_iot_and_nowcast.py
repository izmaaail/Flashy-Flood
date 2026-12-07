"""
Tests for the IoT ingestion path and the serving-time feature assembly.

The freshness tests are the ones that matter operationally: a warning system
that quietly uses a six-hour-old soil reading as if it were current is worse
than one with no sensors at all, because operators stop checking.
"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import iot_store  # noqa: E402
from nowcast import apply_sensor_overrides, features_at, forecast_rain_next_24h  # noqa: E402


@pytest.fixture()
def conn(tmp_path):
    return iot_store.connect(tmp_path / "test.db")


def test_reading_round_trips(conn):
    iot_store.record_reading(conn, "RG-1", "UK_JOSHIMATH", "rain_gauge", 12.5)
    latest = iot_store.latest_readings(conn, "UK_JOSHIMATH")
    assert latest["rain_gauge"]["value"] == 12.5
    assert latest["rain_gauge"]["fresh"] is True


def test_unknown_sensor_type_is_rejected(conn):
    with pytest.raises(ValueError):
        iot_store.record_reading(conn, "X-1", "UK_JOSHIMATH", "vibes", 1.0)


def test_stale_reading_is_returned_but_flagged_and_not_used(conn):
    old = dt.datetime.now() - dt.timedelta(hours=9)
    iot_store.record_reading(conn, "SM-1", "HP_MANALI", "soil_moisture", 0.44, observed_at=old)
    latest = iot_store.latest_readings(conn, "HP_MANALI")
    # Visible, so an operator can see the sensor has gone quiet...
    assert latest["soil_moisture"]["fresh"] is False
    assert latest["soil_moisture"]["age_minutes"] > 180
    # ...but absent from the values the system is allowed to act on.
    assert "soil_moisture" not in iot_store.fresh_values(conn, "HP_MANALI")


def test_latest_reading_wins_over_earlier_one(conn):
    t0 = dt.datetime.now() - dt.timedelta(minutes=40)
    iot_store.record_reading(conn, "RG-1", "SK_LACHEN", "rain_gauge", 3.0, observed_at=t0)
    iot_store.record_reading(conn, "RG-1", "SK_LACHEN", "rain_gauge", 41.0)
    assert iot_store.fresh_values(conn, "SK_LACHEN")["rain_gauge"] == 41.0


def test_sites_do_not_bleed_into_each_other(conn):
    iot_store.record_reading(conn, "RG-1", "SK_LACHEN", "rain_gauge", 9.0)
    assert iot_store.latest_readings(conn, "HP_MANALI") == {}


def test_sensor_override_replaces_soil_and_raises_short_rain_windows():
    base = {"rain_3h": 2.0, "rain_6h": 4.0, "rain_12h": 6.0, "rain_24h": 10.0,
            "rain_72h": 30.0, "soil_0_7": 0.21}
    out, sources = apply_sensor_overrides(base, {"rain_gauge": 60.0, "soil_moisture": 0.47})
    assert out["soil_0_7"] == 0.47
    assert out["rain_6h"] >= 60.0          # gauge beats the grid cell
    assert out["rain_24h"] > base["rain_24h"]
    assert sources["soil_0_7"] == "iot_soil_probe"
    # The original dict must not be mutated — the caller still needs the
    # un-overridden values to show "grid said X, gauge said Y".
    assert base["soil_0_7"] == 0.21


def test_no_sensors_means_no_overrides():
    base = {"rain_6h": 4.0, "soil_0_7": 0.2}
    out, sources = apply_sensor_overrides(base, {})
    assert out == base and sources == {}


def _hourly(n=300):
    idx = pd.date_range("2023-06-01", periods=n, freq="h")
    return pd.DataFrame({
        "time": idx,
        "precip_mm": np.linspace(0, 3, n),
        "soil_0_7": np.linspace(0.2, 0.4, n),
        "soil_7_28": np.linspace(0.2, 0.38, n),
        "temp_c": np.full(n, 20.0),
    })


REF = {"soil_reference": list(np.linspace(0.18, 0.42, 101)),
       "slope_deg": 21.0, "relief_m": 900.0, "upslope_drop_m": 500.0,
       "elevation_m": 1800.0, "hist_flood_pct": 4.2}


def test_features_at_ignores_everything_after_the_issue_time():
    """The serving path must not be able to see the forecast rows that sit
    further down the same dataframe. This is the leak that would make a live
    demo look brilliant and a deployment fail."""
    hourly = _hourly()
    at = hourly["time"].iloc[200]

    poisoned = hourly.copy()
    poisoned.loc[201:, "precip_mm"] = 999.0   # absurd future rain

    assert features_at(hourly, at, REF) == features_at(poisoned, at, REF)


def test_features_at_requires_enough_history():
    hourly = _hourly(80)
    with pytest.raises(ValueError):
        features_at(hourly, hourly["time"].iloc[50], REF)


def test_forecast_rain_is_read_from_the_future_only():
    hourly = _hourly()
    at = hourly["time"].iloc[200]
    expected = hourly.iloc[201:225]["precip_mm"].sum()
    assert forecast_rain_next_24h(hourly, at) == pytest.approx(expected, abs=0.05)
