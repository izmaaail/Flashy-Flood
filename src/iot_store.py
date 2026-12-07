"""
iot_store.py — the IoT half of "multi-source".

PS 26192 asks for real-time IoT inputs. We do not have a sensor network, and
faking a live feed would be dishonest, so what this module provides is the
part that is real and that a deployment actually needs: a working ingestion
path with a defined contract, persistence, freshness handling, and a clear
rule for when a sensor reading overrides the reanalysis estimate.

Design decisions worth defending:

  * SQLite, not a hosted database. The system has to keep working in a
    district control room on an intermittent connection. One file on disk,
    no server process, no credentials.
  * Readings are append-only and timestamped on arrival as well as at
    source, so a late-arriving batch from a sensor that was offline for six
    hours cannot silently masquerade as current data.
  * FRESHNESS IS ENFORCED. A soil-moisture reading older than
    MAX_AGE_MINUTES is not used, and the API says so in its response. A
    warning system that quietly falls back to stale sensor data is worse
    than one with no sensors, because operators stop checking.
  * Sensor readings OVERRIDE the modelled value for the same quantity, and
    the API reports which source was used per field. Ground truth from a
    gauge in the village beats a 9 km reanalysis grid cell every time.

Supported sensor types (the three a hill ward can realistically afford):
  rain_gauge     — tipping-bucket, mm since last report
  soil_moisture  — volumetric water content, m3/m3
  water_level    — stream stage above datum, metres
"""
import datetime as dt
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional

from common import DATA_DIR

DB_PATH = DATA_DIR / "iot" / "readings.db"

SENSOR_TYPES = {
    "rain_gauge": "mm",
    "soil_moisture": "m3/m3",
    "water_level": "m",
}

# How old a reading may be before the system refuses to use it.
MAX_AGE_MINUTES = {
    "rain_gauge": 90,
    "soil_moisture": 180,
    "water_level": 60,     # stage changes fastest, so it goes stale fastest
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    sensor_id    TEXT NOT NULL,
    site_id      TEXT NOT NULL,
    sensor_type  TEXT NOT NULL,
    value        REAL NOT NULL,
    unit         TEXT NOT NULL,
    observed_at  TEXT NOT NULL,
    received_at  TEXT NOT NULL,
    battery_pct  REAL
);
CREATE INDEX IF NOT EXISTS idx_site_type_time
    ON readings (site_id, sensor_type, observed_at DESC);
"""


def connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def record_reading(conn: sqlite3.Connection, sensor_id: str, site_id: str,
                   sensor_type: str, value: float,
                   observed_at: Optional[dt.datetime] = None,
                   battery_pct: Optional[float] = None) -> dict:
    if sensor_type not in SENSOR_TYPES:
        raise ValueError(f"unknown sensor_type {sensor_type!r}; "
                         f"expected one of {sorted(SENSOR_TYPES)}")
    observed = observed_at or dt.datetime.now()
    received = dt.datetime.now()
    conn.execute(
        "INSERT INTO readings (sensor_id, site_id, sensor_type, value, unit, "
        "observed_at, received_at, battery_pct) VALUES (?,?,?,?,?,?,?,?)",
        (sensor_id, site_id, sensor_type, float(value), SENSOR_TYPES[sensor_type],
         observed.isoformat(timespec="seconds"), received.isoformat(timespec="seconds"),
         battery_pct),
    )
    conn.commit()
    return {"sensor_id": sensor_id, "site_id": site_id, "sensor_type": sensor_type,
            "value": float(value), "unit": SENSOR_TYPES[sensor_type],
            "observed_at": observed.isoformat(timespec="seconds")}


def latest_readings(conn: sqlite3.Connection, site_id: str,
                    now: Optional[dt.datetime] = None) -> Dict[str, dict]:
    """Most recent reading per sensor type for a village, each marked fresh
    or stale against that type's maximum age. Stale readings are returned
    (so the operator can see the sensor exists and has gone quiet) but are
    flagged, and the serving layer must not use them."""
    now = now or dt.datetime.now()
    out: Dict[str, dict] = {}
    for sensor_type in SENSOR_TYPES:
        row = conn.execute(
            "SELECT * FROM readings WHERE site_id = ? AND sensor_type = ? "
            "ORDER BY observed_at DESC LIMIT 1", (site_id, sensor_type)).fetchone()
        if row is None:
            continue
        observed = dt.datetime.fromisoformat(row["observed_at"])
        age_min = (now - observed).total_seconds() / 60.0
        out[sensor_type] = {
            "sensor_id": row["sensor_id"],
            "value": row["value"],
            "unit": row["unit"],
            "observed_at": row["observed_at"],
            "age_minutes": round(age_min, 1),
            "fresh": age_min <= MAX_AGE_MINUTES[sensor_type],
            "max_age_minutes": MAX_AGE_MINUTES[sensor_type],
            "battery_pct": row["battery_pct"],
        }
    return out


def fresh_values(conn: sqlite3.Connection, site_id: str,
                 now: Optional[dt.datetime] = None) -> Dict[str, float]:
    """Only the readings the system is allowed to act on."""
    return {k: v["value"] for k, v in latest_readings(conn, site_id, now).items()
            if v["fresh"]}


def list_sensors(conn: sqlite3.Connection) -> List[dict]:
    rows = conn.execute(
        "SELECT sensor_id, site_id, sensor_type, COUNT(*) AS n, "
        "MAX(observed_at) AS last_seen FROM readings "
        "GROUP BY sensor_id, site_id, sensor_type ORDER BY site_id, sensor_type").fetchall()
    return [dict(r) for r in rows]
