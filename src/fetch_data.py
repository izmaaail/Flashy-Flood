"""
fetch_data.py — Varun ML pipeline, stage 0: pull fresh, free, current data.

Why this file exists:
  The original version of this project used a static Kaggle mirror of IMD
  station-gauge rainfall that stopped in 2015. Every currently-updated
  official source we could find (data.gov.in, dataful.in, RBI's Handbook of
  Statistics, IMD's own portal) is either paywalled, renders its data
  client-side with no scrapeable endpoint, or requires an API key. So instead
  of another static file that will look "old" again in a year, this script
  pulls live from a source that stays current on its own.

Data source: Open-Meteo Historical Weather API
  https://open-meteo.com/en/docs/historical-weather-api
  Free, no signup, no API key, no rate-limit wall for this volume of calls.
  It serves ECMWF ERA5 / ERA5-Land reanalysis — a satellite- and
  model-blended gridded product, not a raw rain-gauge reading. That's a real
  trade-off (see the model card), but ERA5 is one of the most widely used
  reanalysis products in published climate science, and it is updated
  continuously, so this script will pull genuinely current data whenever
  it's run again next year, next month, or next week.

What it does:
  For each of the 36 IMD meteorological subdivisions, fetches daily total
  precipitation at an approximate subdivision-centroid coordinate from
  START_YEAR to the most recent complete month, aggregates it to monthly
  totals, and writes a wide-format CSV (SUBDIVISION, YEAR, JAN..DEC,
  Jun-Sep) that is a drop-in replacement for the old rainfall_india.csv —
  prepare_data.py does not need to know the data came from a different
  place.

Run it:
  python src/fetch_data.py
  (takes roughly 2-6 minutes for all 36 subdivisions x ~34 years. The free,
  no-key tier of this API rate-limits after a couple dozen calls in quick
  succession — this script backs off and retries automatically when that
  happens, and it's safe to just re-run it if it still gets interrupted:
  it skips subdivisions already present in data/raw/rainfall_india.csv
  instead of re-fetching and re-spending your rate-limit budget on them.)
"""
import time
import datetime as dt
from pathlib import Path

import requests
import pandas as pd

RAW_DIR = Path("data/raw")
OUT_PATH = RAW_DIR / "rainfall_india.csv"

START_YEAR = 1991  # Open-Meteo's archive goes back to 1940, but we cap the
                    # request window here to keep the fetch fast; this still
                    # gives 30+ years, plenty for the modeling task.
API_URL = "https://archive-api.open-meteo.com/v1/archive"
SLEEP_BETWEEN_CALLS = 3.0   # seconds between successful calls — polite pacing
MAX_RETRIES = 5             # retries on 429 before giving up on a subdivision
BACKOFF_BASE_SECONDS = 20   # first retry waits ~20s, then 40s, 80s, ... (capped)
BACKOFF_CAP_SECONDS = 120

MONTH_COLS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
              "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]

# Approximate centroid coordinates for the 36 IMD meteorological
# subdivisions. These are representative points (roughly the geographic /
# population centre of each subdivision), not official IMD station
# coordinates — a necessary simplification since we're substituting a
# gridded reanalysis product for IMD's own station network. Documented
# plainly in the model card.
SUBDIVISIONS = {
    "ANDAMAN & NICOBAR ISLANDS": (11.70, 92.70),
    "ARUNACHAL PRADESH": (28.20, 94.70),
    "ASSAM & MEGHALAYA": (26.20, 92.90),
    "NAGA MANI MIZO TRIPURA": (24.80, 93.90),
    "SUB HIMALAYAN WEST BENGAL & SIKKIM": (27.00, 88.50),
    "GANGETIC WEST BENGAL": (23.00, 87.90),
    "ODISHA": (20.90, 85.10),
    "JHARKHAND": (23.60, 85.30),
    "BIHAR": (25.60, 85.10),
    "EAST UTTAR PRADESH": (26.80, 82.20),
    "WEST UTTAR PRADESH": (28.60, 79.40),
    "UTTARAKHAND": (30.10, 79.20),
    "HARYANA CHANDIGARH & DELHI": (29.20, 76.30),
    "PUNJAB": (31.10, 75.30),
    "HIMACHAL PRADESH": (31.80, 77.20),
    "JAMMU & KASHMIR": (34.00, 76.50),
    "WEST RAJASTHAN": (26.90, 71.20),
    "EAST RAJASTHAN": (26.50, 75.80),
    "WEST MADHYA PRADESH": (22.70, 75.90),
    "EAST MADHYA PRADESH": (23.20, 79.90),
    "GUJARAT REGION": (22.30, 72.60),
    "SAURASHTRA & KUTCH": (22.30, 70.80),
    "KONKAN & GOA": (16.70, 73.50),
    "MADHYA MAHARASHTRA": (18.50, 74.50),
    "MARATHWADA": (19.10, 76.40),
    "VIDARBHA": (21.10, 79.00),
    "CHHATTISGARH": (21.30, 81.60),
    "COASTAL ANDHRA PRADESH": (16.50, 80.60),
    "TELANGANA": (17.90, 79.50),
    "RAYALASEEMA": (14.50, 78.50),
    "TAMIL NADU & PUDUCHERRY": (11.10, 78.70),
    "COASTAL KARNATAKA": (13.30, 74.80),
    "NORTH INTERIOR KARNATAKA": (15.90, 75.70),
    "SOUTH INTERIOR KARNATAKA": (12.90, 76.60),
    "KERALA": (10.50, 76.30),
    "LAKSHADWEEP": (10.50, 72.60),
}


def last_complete_month_end() -> dt.date:
    """Open-Meteo's archive lags a few days behind real-time; stay safely
    inside the previous full calendar month."""
    today = dt.date.today()
    first_of_this_month = today.replace(day=1)
    last_day_prev_month = first_of_this_month - dt.timedelta(days=1)
    return last_day_prev_month


def fetch_subdivision(name: str, lat: float, lon: float, end_date: dt.date) -> pd.DataFrame:
    """Fetch daily precipitation for one subdivision and aggregate to
    monthly totals. Returns a tidy DataFrame: SUBDIVISION, YEAR, MONTH, mm.
    Retries with exponential backoff on HTTP 429 (rate limited) — the free,
    no-key tier of this API will start returning 429s after a couple dozen
    calls in quick succession, so this is expected behaviour, not a failure."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": f"{START_YEAR}-01-01",
        "end_date": end_date.isoformat(),
        "daily": "precipitation_sum",
        "timezone": "auto",
    }

    for attempt in range(MAX_RETRIES + 1):
        resp = requests.get(API_URL, params=params, timeout=60)
        if resp.status_code == 429:
            if attempt == MAX_RETRIES:
                resp.raise_for_status()  # give up, let caller's except clause handle it
            retry_after = resp.headers.get("Retry-After")
            wait = float(retry_after) if retry_after else min(
                BACKOFF_BASE_SECONDS * (2 ** attempt), BACKOFF_CAP_SECONDS)
            print(f"rate-limited, waiting {wait:.0f}s (retry {attempt + 1}/{MAX_RETRIES})...", end=" ", flush=True)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        break

    payload = resp.json()
    daily = payload.get("daily", {})
    dates = daily.get("time", [])
    precip = daily.get("precipitation_sum", [])
    if not dates:
        raise RuntimeError(f"No daily data returned for {name} ({lat},{lon})")

    df = pd.DataFrame({"date": pd.to_datetime(dates), "precip_mm": precip})
    df["YEAR"] = df["date"].dt.year
    df["MONTH"] = df["date"].dt.month
    monthly = df.groupby(["YEAR", "MONTH"])["precip_mm"].sum().reset_index()
    monthly["SUBDIVISION"] = name
    return monthly


def to_wide(monthly_long: pd.DataFrame) -> pd.DataFrame:
    """Reshape long (SUBDIVISION, YEAR, MONTH, precip_mm) into the wide
    SUBDIVISION, YEAR, JAN..DEC, Jun-Sep format prepare_data.py expects."""
    wide = monthly_long.pivot_table(
        index=["SUBDIVISION", "YEAR"], columns="MONTH", values="precip_mm"
    ).reset_index()
    wide.columns = ["SUBDIVISION", "YEAR"] + MONTH_COLS[: len(wide.columns) - 2]
    # Guarantee all 12 month columns exist even if the last calendar year is
    # partial (current year, still in progress).
    for i, col in enumerate(MONTH_COLS, start=1):
        if col not in wide.columns:
            wide[col] = pd.NA
    wide["Jun-Sep"] = wide[["JUN", "JUL", "AUG", "SEP"]].sum(axis=1, min_count=4)
    return wide[["SUBDIVISION", "YEAR"] + MONTH_COLS + ["Jun-Sep"]]


def already_fetched_subdivisions() -> set:
    """Subdivisions already present in an existing data/raw/rainfall_india.csv
    from a prior (possibly interrupted) run — skipped on re-run so a 429
    partway through doesn't cost you the calls you already spent."""
    if not OUT_PATH.exists():
        return set()
    try:
        existing = pd.read_csv(OUT_PATH)
        return set(existing["SUBDIVISION"].unique())
    except Exception:
        return set()


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    end_date = last_complete_month_end()

    done = already_fetched_subdivisions()
    todo = {name: coords for name, coords in SUBDIVISIONS.items() if name not in done}

    if done:
        print(f"Found {len(done)}/{len(SUBDIVISIONS)} subdivisions already in {OUT_PATH} — resuming, "
              f"{len(todo)} left to fetch. Delete the file first if you want a full clean re-fetch.")
    print(f"Fetching {START_YEAR}-01-01 through {end_date.isoformat()} "
          f"for {len(todo)} subdivisions from Open-Meteo (ERA5 reanalysis)...")

    new_frames = []
    failed = []
    for i, (name, (lat, lon)) in enumerate(todo.items(), start=1):
        print(f"  [{i:2d}/{len(todo)}] {name} ({lat}, {lon})...", end=" ", flush=True)
        try:
            monthly = fetch_subdivision(name, lat, lon, end_date)
            new_frames.append(monthly)
            print(f"ok, {monthly['YEAR'].nunique()} years")
        except requests.RequestException as e:
            print(f"FAILED ({e}) — skipping this subdivision for now")
            failed.append(name)
        time.sleep(SLEEP_BETWEEN_CALLS)

    if not new_frames and not done:
        raise SystemExit("No subdivisions fetched successfully — check network access to "
                          "archive-api.open-meteo.com and try again.")

    # Merge with whatever was already on disk from a prior run.
    frames_to_combine = []
    if done and OUT_PATH.exists():
        frames_to_combine.append(pd.read_csv(OUT_PATH))
    if new_frames:
        new_long = pd.concat(new_frames, ignore_index=True)
        frames_to_combine.append(to_wide(new_long))

    wide_df = pd.concat(frames_to_combine, ignore_index=True) if len(frames_to_combine) > 1 else frames_to_combine[0]
    wide_df = wide_df.drop_duplicates(subset=["SUBDIVISION", "YEAR"], keep="last")
    wide_df = wide_df.sort_values(["SUBDIVISION", "YEAR"]).reset_index(drop=True)
    wide_df.to_csv(OUT_PATH, index=False)

    print(f"\nWrote {len(wide_df)} subdivision-year rows to {OUT_PATH}")
    print(f"Years covered: {wide_df['YEAR'].min()}-{wide_df['YEAR'].max()}")
    print(f"Subdivisions covered: {wide_df['SUBDIVISION'].nunique()}/{len(SUBDIVISIONS)}")
    if failed:
        print(f"\nStill missing ({len(failed)}): {', '.join(failed)}")
        print("Just re-run `python src/fetch_data.py` again — it'll only retry these, "
              "and a short wait between runs usually clears the rate limit.")
    print("\nSource: Open-Meteo Historical Weather API (open-meteo.com), "
          "serving ECMWF ERA5 reanalysis. Free, no key required, CC-BY 4.0 attribution.")
    if wide_df['SUBDIVISION'].nunique() == len(SUBDIVISIONS):
        print("Next: python src/prepare_data.py")


if __name__ == "__main__":
    main()
