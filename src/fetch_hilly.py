"""
fetch_hilly.py — flash-flood pipeline, stage 0: multi-source data acquisition.

Downloads historical rainfall + soil-moisture data from Open-Meteo ERA5-Land
for the hyper-local hill-site registry.

IMPORTANT:
- Every successful village is written to disk immediately.
- Re-running the script resumes from villages already present.
- A rate-limited village is skipped instead of blocking the entire run.
- Existing data is never discarded.
"""
import datetime as dt
import math
import os
import time
from pathlib import Path

import pandas as pd
import requests

from hill_sites import SITES

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
HOURLY_PATH = RAW_DIR / "hilly_hourly.csv.gz"
TERRAIN_PATH = RAW_DIR / "site_terrain.csv"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"

START_YEAR = 2016
HOURLY_VARS = "precipitation,soil_moisture_0_to_7cm,soil_moisture_7_to_28cm,temperature_2m"

# Keep retries short. A 429 is a quota/rate-limit response; waiting many minutes
# for every site makes the whole pipeline fragile. The next run can resume.
MAX_RETRIES = 1
BACKOFF_BASE_SECONDS = 20
BACKOFF_CAP_SECONDS = 60

GRID_OFFSET_DEG = 0.01


def last_complete_month_end() -> dt.date:
    today = dt.date.today()
    return today.replace(day=1) - dt.timedelta(days=1)


def _get_with_backoff(url: str, params: dict) -> dict:
    """GET with a short retry on HTTP 429, then raise so the caller can skip."""
    for attempt in range(MAX_RETRIES + 1):
        resp = requests.get(url, params=params, timeout=120)
        if resp.status_code == 429:
            if attempt == MAX_RETRIES:
                resp.raise_for_status()
            retry_after = resp.headers.get("Retry-After")
            wait = float(retry_after) if retry_after else min(
                BACKOFF_BASE_SECONDS * (2 ** attempt), BACKOFF_CAP_SECONDS
            )
            print(
                f"rate-limited; waiting {wait:.0f}s, then this site will be skipped "
                f"if the limit remains (retry {attempt + 1}/{MAX_RETRIES})...",
                end=" ",
                flush=True,
            )
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("unreachable")


# --------------------------------------------------------------------------
# Terrain
# --------------------------------------------------------------------------

def elevation_grid_coords(lat: float, lon: float, step: float = GRID_OFFSET_DEG):
    return [
        (lat + dy * step, lon + dx * step)
        for dy in (1, 0, -1)
        for dx in (-1, 0, 1)
    ]


def terrain_from_elevations(lat: float, elevations, step: float = GRID_OFFSET_DEG) -> dict:
    if len(elevations) != 9 or any(e is None for e in elevations):
        raise ValueError("need 9 valid elevations")
    z = [float(e) for e in elevations]
    dy_m = step * 111_320.0
    dx_m = step * 111_320.0 * max(math.cos(math.radians(lat)), 0.1)

    dzdx = (z[5] - z[3]) / (2 * dx_m)
    dzdy = (z[1] - z[7]) / (2 * dy_m)
    slope_deg = math.degrees(math.atan(math.hypot(dzdx, dzdy)))

    return {
        "elevation_m": round(z[4], 1),
        "slope_deg": round(slope_deg, 2),
        "relief_m": round(max(z) - min(z), 1),
        "upslope_drop_m": round(max(z) - z[4], 1),
    }


def fetch_terrain() -> pd.DataFrame:
    print(
        f"Fetching terrain (slope / relief) for {len(SITES)} villages from "
        "Open-Meteo Elevation API (Copernicus DEM GLO-90)..."
    )
    rows = []
    for i, site in enumerate(SITES.values(), start=1):
        coords = elevation_grid_coords(site.lat, site.lon)
        params = {
            "latitude": ",".join(f"{c[0]:.4f}" for c in coords),
            "longitude": ",".join(f"{c[1]:.4f}" for c in coords),
        }
        print(f"  [{i:2d}/{len(SITES)}] {site.name}...", end=" ", flush=True)
        payload = _get_with_backoff(ELEVATION_URL, params)
        terrain = terrain_from_elevations(site.lat, payload["elevation"])
        rows.append({
            "site_id": site.site_id, "name": site.name, "ward": site.ward,
            "district": site.district, "state": site.state,
            "lat": site.lat, "lon": site.lon, "basin": site.basin, **terrain,
        })
        print(
            f"{terrain['elevation_m']:.0f} m, slope {terrain['slope_deg']:.1f}deg, "
            f"relief {terrain['relief_m']:.0f} m"
        )
        time.sleep(0.5)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Hourly weather + soil
# --------------------------------------------------------------------------

def fetch_site_hourly(site, end_date: dt.date) -> pd.DataFrame:
    params = {
        "latitude": site.lat,
        "longitude": site.lon,
        "start_date": f"{START_YEAR}-01-01",
        "end_date": end_date.isoformat(),
        "hourly": HOURLY_VARS,
        "timezone": "Asia/Kolkata",
    }
    payload = _get_with_backoff(ARCHIVE_URL, params)
    hourly = payload.get("hourly", {})
    if not hourly.get("time"):
        raise RuntimeError(f"no hourly data returned for {site.name}")

    df = pd.DataFrame({
        "time": pd.to_datetime(hourly["time"]),
        "precip_mm": hourly.get("precipitation"),
        "soil_0_7": hourly.get("soil_moisture_0_to_7cm"),
        "soil_7_28": hourly.get("soil_moisture_7_to_28cm"),
        "temp_c": hourly.get("temperature_2m"),
    })
    df.insert(0, "site_id", site.site_id)
    return df


def already_fetched() -> set:
    if not HOURLY_PATH.exists():
        return set()
    try:
        existing = pd.read_csv(HOURLY_PATH, usecols=["site_id"])
        return set(existing["site_id"].dropna().unique())
    except Exception as e:
        print(f"Warning: could not inspect {HOURLY_PATH.name}: {e}")
        return set()


def append_site_to_disk(df: pd.DataFrame):
    """
    Persist ONE successful site immediately.

    This is the key reliability fix: if the next site gets HTTP 429 or the
    user presses Ctrl+C, earlier successful downloads are not lost.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if HOURLY_PATH.exists():
        try:
            old = pd.read_csv(HOURLY_PATH, parse_dates=["time"])
            combined = pd.concat([old, df], ignore_index=True)
        except Exception:
            # Do not silently destroy a readable file. If it cannot be read,
            # fail loudly so the user can inspect it.
            raise RuntimeError(
                f"Existing {HOURLY_PATH} could not be read safely; "
                "it was not overwritten."
            )
    else:
        combined = df.copy()

    combined = combined.drop_duplicates(
        subset=["site_id", "time"], keep="last"
    ).sort_values(["site_id", "time"]).reset_index(drop=True)

    # Atomic replace: write a temporary gzip next to the target, then rename.
    tmp_path = HOURLY_PATH.with_suffix(".tmp.csv.gz")
    combined.to_csv(tmp_path, index=False, compression="gzip")
    os.replace(tmp_path, HOURLY_PATH)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not TERRAIN_PATH.exists():
        terrain = fetch_terrain()
        terrain.to_csv(TERRAIN_PATH, index=False)
        print(f"Wrote {TERRAIN_PATH}\n")
    else:
        print(
            f"{TERRAIN_PATH} already present — skipping terrain fetch "
            "(delete it to refresh).\n"
        )

    end_date = last_complete_month_end()
    done = already_fetched()
    todo = [s for s in SITES.values() if s.site_id not in done]

    print(
        f"Historical coverage currently: {len(done)}/{len(SITES)} villages."
    )

    if not todo:
        print("Nothing left to fetch.")
        return

    print(
        f"Fetching hourly rainfall + soil moisture, {START_YEAR}-01-01 to "
        f"{end_date.isoformat()}, for {len(todo)} remaining villages."
    )
    print(
        "Each successful village is saved immediately. Rate-limited villages "
        "are skipped so the run never throws away completed work.\n"
    )

    failed = []
    newly_saved = 0

    for i, site in enumerate(todo, start=1):
        print(
            f"  [{i:2d}/{len(todo)}] {site.name}, {site.district} "
            f"({site.lat}, {site.lon})...",
            end=" ",
            flush=True,
        )
        try:
            df = fetch_site_hourly(site, end_date)
            append_site_to_disk(df)
            newly_saved += 1
            print(
                f"OK — {len(df):,} hourly records saved "
                f"({HOURLY_PATH.stat().st_size / 1e6:.1f} MB total)"
            )
        except (requests.RequestException, RuntimeError, ValueError) as e:
            print(f"SKIPPED ({e})")
            failed.append(site.name)

        time.sleep(2.0)

    final_done = already_fetched()
    print(
        f"\nSaved this run: {newly_saved} | "
        f"Historical coverage: {len(final_done)}/{len(SITES)} villages."
    )

    if HOURLY_PATH.exists():
        out = pd.read_csv(HOURLY_PATH, parse_dates=["time"])
        print(
            f"File: {HOURLY_PATH} | {len(out):,} hourly records | "
            f"{out.site_id.nunique()} villages"
        )
        print(f"Period: {out.time.min()} to {out.time.max()}")

    if failed:
        print(
            "\nStill pending: "
            + ", ".join(failed)
            + "\nRe-run this script later. Previously saved villages will be skipped."
        )

    print(
        "\nSources: Open-Meteo ERA5-Land historical weather/soil data and "
        "Copernicus DEM GLO-90 via Open-Meteo Elevation API."
    )
    if len(final_done) >= 20:
        print(
            "\nYou can continue the ML pipeline with the data-ready villages:"
            "\n  python src/prepare_flash.py"
            "\n  python src/train_flash.py"
        )


if __name__ == "__main__":
    main()
