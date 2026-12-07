"""
Tests for prepare_flash.py.

The single most important test in this repo is
`test_label_window_is_strictly_in_the_future` — if that one is wrong, every
metric the project reports is worthless, and it would still look fine.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prepare_flash import (build_site_frame, forward_max_burst,  # noqa: E402
                           rolling_rain_features, trigger_threshold)


def _hourly(n_hours=24 * 400, seed=0, start="2018-01-01"):
    """A synthetic but realistically-shaped hourly record: mostly dry hours,
    occasional bursts, soil moisture that responds to rain."""
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, periods=n_hours, freq="h")
    rain = rng.gamma(0.4, 1.2, n_hours) * (rng.random(n_hours) < 0.18)
    burst_starts = rng.choice(n_hours - 8, size=n_hours // 900, replace=False)
    for b in burst_starts:
        rain[b:b + 6] += rng.uniform(8, 25, 6)
    soil = pd.Series(rain).ewm(halflife=48).mean().values * 0.05 + 0.22
    return pd.DataFrame({
        "time": times, "precip_mm": rain,
        "soil_0_7": soil, "soil_7_28": soil * 0.95,
        "temp_c": 18 + 6 * np.sin(np.arange(n_hours) / 24),
    })


def test_rolling_rain_windows_are_backward_looking():
    precip = pd.Series([0.0] * 10 + [5.0] + [0.0] * 10,
                       index=pd.date_range("2020-01-01", periods=21, freq="h"))
    feats = rolling_rain_features(precip)
    spike = precip.index[10]
    # The 3-hour accumulation must see the spike at the spike hour and for two
    # hours after, and must NOT see it before.
    assert feats.loc[spike, "rain_3h"] == 5.0
    assert feats.loc[precip.index[9], "rain_3h"] == 0.0
    assert feats.loc[precip.index[12], "rain_3h"] == 5.0
    assert feats.loc[precip.index[13], "rain_3h"] == 0.0


def test_label_window_is_strictly_in_the_future():
    """forward_max_burst at time t must depend only on rain after t.

    Verified by construction: a single 6-hour burst placed at a known hour
    must light up the label for the 24 issue hours BEFORE it and for none
    after it.
    """
    n = 200
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    precip = pd.Series(np.zeros(n), index=idx)
    burst_at = 100
    precip.iloc[burst_at:burst_at + 6] = 10.0   # 60 mm over six hours

    fut = forward_max_burst(precip, burst_hours=6, lead_hours=24)

    # The burst's 6-hour sum first completes at burst_at+5, so issue times
    # from burst_at+5-24 up to burst_at+5-1 must see it...
    assert fut.iloc[burst_at + 5 - 24] == 60.0
    assert fut.iloc[burst_at + 4] == 60.0
    # ...and an issue time AT or AFTER the completed burst must not, because
    # by then the event is no longer in the future.
    assert fut.iloc[burst_at + 5] < 60.0
    # An issue time well before the window must see nothing.
    assert fut.iloc[burst_at - 40] == 0.0


def test_trigger_threshold_respects_the_floor_in_a_dry_place():
    dry = pd.Series(np.zeros(5000))       # a Leh-like record
    assert trigger_threshold(dry) == 20.0


def test_trigger_threshold_is_local_not_national():
    rng = np.random.default_rng(1)
    wet = pd.Series(rng.gamma(3, 12, 20000))    # Sohra-like
    dry = pd.Series(rng.gamma(1, 1.5, 20000))   # Leh-like
    assert trigger_threshold(wet) > trigger_threshold(dry)


def test_build_site_frame_fits_thresholds_on_training_years_only():
    hourly = _hourly()
    first_test_year = 2018 + 1
    frame = build_site_frame(hourly, first_test_year)
    # Recomputing the threshold from the training slice alone must reproduce
    # exactly what build_site_frame stored — i.e. the test years did not
    # contribute to the definition of the target.
    burst = (hourly.set_index("time")["precip_mm"].rolling(6, min_periods=6).sum())
    expected = trigger_threshold(burst[burst.index.year < first_test_year])
    assert abs(frame.attrs["trigger_mm_6h"] - expected) < 1e-9


def test_issue_times_are_three_hourly():
    frame = build_site_frame(_hourly(24 * 60), 2018)
    hours = set(pd.to_datetime(frame["time"]).dt.hour)
    assert hours <= {0, 3, 6, 9, 12, 15, 18, 21}


def test_soil_wetness_percentile_is_bounded():
    frame = build_site_frame(_hourly(), 2019)
    pct = frame["soil_wetness_pct"].dropna()
    assert pct.min() >= 0.0 and pct.max() <= 100.0


def test_events_are_rare_but_present():
    """A sanity check on the label itself: if the trigger quantile ever
    produced 0% or 40% positives, the whole evaluation framing would be
    wrong and every downstream number misleading."""
    frame = build_site_frame(_hourly(24 * 800, seed=5), 2019)
    rate = frame["event"].dropna().mean()
    assert 0.0 < rate < 0.25, f"implausible event base rate {rate:.3f}"
