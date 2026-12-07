"""
simulate_iot.py — a stand-in sensor field for demos and integration testing.

This does NOT pretend to be a real sensor network. It is a client that speaks
the same HTTP contract a real tipping-bucket gauge or soil probe would speak,
so the ingestion path, the freshness policy and the override logic can be
exercised end to end before any hardware exists.

Usage (with the API already running on :8000):
    python scripts/simulate_iot.py --site UK_JOSHIMATH --storm
    python scripts/simulate_iot.py --all --interval 10

  --storm   ramps one village from light rain to a cloudburst over ~2 minutes
            and pushes the soil probe towards saturation, so you can watch the
            dashboard climb Normal -> Watch -> Alert -> Warning live.
  --all     sends one quiet routine reading from every village, which is what
            the network looks like on an ordinary day.
"""
import argparse
import time

import requests

API = "http://127.0.0.1:8000"

STORM_RAIN_MM = [0.4, 1.2, 3.5, 9.0, 18.0, 32.0, 55.0, 78.0, 92.0]
STORM_SOIL = [0.28, 0.31, 0.34, 0.38, 0.41, 0.44, 0.46, 0.47, 0.48]


def send(sensor_id, site_id, sensor_type, value, battery=None):
    r = requests.post(f"{API}/iot/reading", json={
        "sensor_id": sensor_id, "site_id": site_id, "sensor_type": sensor_type,
        "value": value, "battery_pct": battery}, timeout=10)
    status = "ok" if r.ok else f"FAILED {r.status_code} {r.text[:120]}"
    print(f"  {site_id:<16} {sensor_type:<14} {value:>7.2f}  {status}")
    return r.ok


def storm(site_id, interval):
    print(f"Simulating a developing cloudburst over {site_id}. "
          f"Watch the dashboard at {API}/\n")
    for i, (rain, soil) in enumerate(zip(STORM_RAIN_MM, STORM_SOIL), start=1):
        print(f"t+{i * interval:>3}s")
        send(f"{site_id}-RG-01", site_id, "rain_gauge", rain, battery=82 - i)
        send(f"{site_id}-SM-01", site_id, "soil_moisture", soil, battery=77 - i)
        send(f"{site_id}-WL-01", site_id, "water_level", 0.6 + rain / 40, battery=68 - i)
        time.sleep(interval)
    print("\nStorm sequence complete. Refresh the dashboard for this village.")


def quiet_round():
    sites = requests.get(f"{API}/villages", timeout=10).json()["villages"]
    print(f"Sending one routine reading from each of {len(sites)} villages.\n")
    for s in sites:
        sid = s["site_id"]
        send(f"{sid}-RG-01", sid, "rain_gauge", 0.2, battery=91)
        send(f"{sid}-SM-01", sid, "soil_moisture", 0.26, battery=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="UK_JOSHIMATH")
    ap.add_argument("--storm", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--interval", type=float, default=8.0)
    args = ap.parse_args()

    try:
        requests.get(f"{API}/health", timeout=5).raise_for_status()
    except Exception as e:
        raise SystemExit(f"API not reachable at {API} — start it with `make serve` first. ({e})")

    if args.all:
        quiet_round()
    else:
        storm(args.site, args.interval)


if __name__ == "__main__":
    main()
