"""
serve.py — the operational layer.

A real FastAPI service that turns the trained artifacts into village-level
flash-flood warnings over HTTP, ingests IoT sensor readings, and serves a
control-room dashboard at /.

Run:
    uvicorn serve:app --reload --port 8000      (from the src/ directory)
    python -m uvicorn src.serve:app --port 8000 (from the repo root)
Either works: every path below is resolved relative to this file, not to the
shell's working directory.

Endpoints
  GET  /                          control-room dashboard (single page, no CDN)
  GET  /health                    liveness + which artifacts are loaded
  GET  /villages                  the village registry with terrain attributes
  GET  /flash/warnings            every village, ranked by current risk
  GET  /flash/warning/{site_id}   one village, with the full risk breakdown
  POST /flash/simulate            what-if: perturb conditions and re-score
  POST /iot/reading               ingest one sensor reading
  GET  /iot/sensors               sensors seen, with last-heard-from time
  GET  /metrics                   the held-out evaluation numbers, unedited
  GET  /model_card                the full write-up as markdown

Legacy seasonal endpoints (/subdivisions, /predict/monsoon-outlook,
/regime/{subdivision}) are mounted only if the seasonal pipeline has been
run; they provide the slower-moving monsoon context the flash-flood model
deliberately does not model.
"""
import datetime as dt
import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from common import MODELS_DIR, OUTPUTS_DIR, PROCESSED_DIR, warning_level
from hill_sites import SITES, get_site
import iot_store
import nowcast
from risk_index import compute_risk, response_time_minutes

app = FastAPI(
    title="Flash-Flood Early Warning API — hilly regions",
    version="1.0.0",
    description="Village-level flash-flood warnings from rainfall, soil moisture, "
                "terrain, historical flood exposure and IoT sensors. "
                "SIH 2026 PS 26192. See /model_card for what it can and cannot do.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# Artifact loading — optional, so the service starts and tells you what's
# missing instead of dying with a traceback in front of the judges.
# --------------------------------------------------------------------------

def _try_load(fn, label):
    try:
        return fn(), None
    except Exception as e:  # noqa: BLE001 - we genuinely want any failure reported
        return None, f"{label}: {type(e).__name__}: {e}"


LOAD_ERRORS: List[str] = []

_bundle, err = _try_load(lambda: joblib.load(MODELS_DIR / "flash_warning_hgb.joblib"),
                         "flash classifier")
if err:
    LOAD_ERRORS.append(err)
FLASH_MODEL = _bundle["model"] if _bundle else None
FLASH_FEATURES = _bundle["features"] if _bundle else []
FLASH_THRESHOLD = _bundle["threshold"] if _bundle else 0.5              # rings the bell
FLASH_ANCHOR = (_bundle.get("threshold_balanced") or FLASH_THRESHOLD) if _bundle else 0.5

REFERENCE, err = _try_load(
    lambda: json.loads((MODELS_DIR / "flash_reference.json").read_text()), "flash reference")
if err:
    LOAD_ERRORS.append(err)

METRICS, err = _try_load(
    lambda: json.loads((MODELS_DIR / "flash_metrics.json").read_text()), "flash metrics")
if err:
    LOAD_ERRORS.append(err)

IOT = iot_store.connect()

# Legacy seasonal artifacts (optional)
SEASONAL, err = _try_load(lambda: {
    "clf": joblib.load(MODELS_DIR / "monsoon_risk_rf.joblib"),
    "regimes": pd.read_csv(PROCESSED_DIR / "subdivision_regimes.csv"),
}, "seasonal monsoon model (optional)")

READY = FLASH_MODEL is not None and REFERENCE is not None


def _require_ready():
    if not READY:
        raise HTTPException(503, {
            "error": "Flash-flood artifacts are not loaded.",
            "fix": "Run: python src/fetch_hilly.py && python src/prepare_flash.py "
                   "&& python src/train_flash.py",
            "details": LOAD_ERRORS,
        })


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------

class ReadingIn(BaseModel):
    sensor_id: str = Field(..., examples=["UK-JOSH-RG-01"])
    site_id: str = Field(..., description="Must be a village from GET /villages")
    sensor_type: str = Field(..., description="rain_gauge | soil_moisture | water_level")
    value: float
    observed_at: Optional[dt.datetime] = Field(
        None, description="Sensor clock time; defaults to arrival time.")
    battery_pct: Optional[float] = None


class SimulateIn(BaseModel):
    site_id: str
    overrides: Dict[str, float] = Field(
        default_factory=dict,
        description="Feature values to replace, e.g. {\"rain_6h\": 85, "
                    "\"soil_wetness_pct\": 95}. Anything not given keeps its current value.")


# --------------------------------------------------------------------------
# Core scoring
# --------------------------------------------------------------------------

def _hourly_for(site, mode: str):
    """Returns (dataframe, mode_used, note)."""
    if mode in ("auto", "live"):
        try:
            return nowcast.fetch_live_hourly(site), "live", None
        except Exception as e:  # noqa: BLE001
            if mode == "live":
                raise HTTPException(503, f"Live feed unavailable: {e}")
            note = (f"Live feed unavailable ({type(e).__name__}); replayed the most recent "
                    f"hour in the historical archive instead.")
            return nowcast.load_replay_hourly(site.site_id), "replay", note
    return nowcast.load_replay_hourly(site.site_id), "replay", None


def score_site(site_id: str, mode: str = "auto", at: Optional[str] = None,
               overrides: Optional[Dict[str, float]] = None) -> dict:
    _require_ready()
    try:
        site = get_site(site_id)
    except KeyError:
        raise HTTPException(404, f"Unknown village {site_id!r}. See GET /villages.")
    ref = REFERENCE["sites"].get(site.site_id)
    if ref is None:
        raise HTTPException(503, f"No fitted reference for {site.site_id} — re-run prepare_flash.py")

    hourly, mode_used, note = _hourly_for(site, mode)
    at_time = (pd.Timestamp(at) if at else
               pd.Timestamp(hourly["time"].max() if mode_used == "replay" else dt.datetime.now()))
    # Snap to the last hour we actually have data for.
    available = hourly.loc[hourly["time"] <= at_time, "time"]
    if available.empty:
        raise HTTPException(400, f"No data at or before {at_time} for {site.name}.")
    at_time = pd.Timestamp(available.max())

    features = nowcast.features_at(hourly, at_time, ref)

    sensors = iot_store.latest_readings(IOT, site.site_id)
    fresh = {k: v["value"] for k, v in sensors.items() if v["fresh"]}
    features, sensor_sources = nowcast.apply_sensor_overrides(features, fresh)

    applied_overrides = {}
    if overrides:
        for k, v in overrides.items():
            if k not in FLASH_FEATURES:
                raise HTTPException(400, f"{k!r} is not a model feature. "
                                         f"Valid: {FLASH_FEATURES}")
            features[k] = float(v)
            applied_overrides[k] = float(v)

    row = pd.DataFrame([{f: features.get(f) for f in FLASH_FEATURES}])
    probability = float(FLASH_MODEL.predict_proba(row)[0, 1])

    risk = compute_risk(
        probability=probability,
        operating_threshold=FLASH_ANCHOR,
        soil_wetness_pct=features.get("soil_wetness_pct") or 0.0,
        slope_deg=ref["slope_deg"], relief_m=ref["relief_m"],
        hist_flood_pct=ref.get("hist_flood_pct"),
    )

    return {
        "site_id": site.site_id,
        "village": site.name,
        "ward": site.ward,
        "district": site.district,
        "state": site.state,
        "basin": site.basin,
        "lat": site.lat, "lon": site.lon,
        "valid_at": at_time.isoformat(),
        "lead_time_hours": REFERENCE["lead_hours"],
        **risk,
        "event_probability_24h": round(probability, 4),
        "warning_threshold": round(FLASH_THRESHOLD, 4),
        "risk_anchor_threshold": round(FLASH_ANCHOR, 4),
        "would_issue_warning": bool(probability >= FLASH_THRESHOLD),
        "trigger_rainfall_mm_6h": ref["trigger_mm_6h"],
        "conditions": {
            "rain_6h_mm": round(features["rain_6h"], 1),
            "rain_24h_mm": round(features["rain_24h"], 1),
            "rain_72h_mm": round(features["rain_72h"], 1),
            "antecedent_index_mm": round(features["api_mm"], 1),
            "soil_moisture_0_7cm": round(features["soil_0_7"], 3),
            "soil_wetness_percentile": round(features.get("soil_wetness_pct") or 0.0, 1),
            "slope_deg": ref["slope_deg"],
            "relief_m": ref["relief_m"],
            "historical_flooded_area_pct": ref.get("hist_flood_pct"),
        },
        "forecast_rain_next_24h_mm": (
            nowcast.forecast_rain_next_24h(hourly, at_time) if mode_used == "live" else None),
        "data_mode": mode_used,
        "field_sources": sensor_sources or None,
        "sensors": sensors or None,
        "overrides_applied": applied_overrides or None,
        "note": note,
    }


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------

@app.get("/health")
def health():
    return {
        "status": "ok" if READY else "degraded",
        "flash_model_loaded": FLASH_MODEL is not None,
        "seasonal_model_loaded": SEASONAL is not None,
        "villages": len(SITES),
        "load_errors": LOAD_ERRORS or None,
    }


@app.get("/villages")
def villages():
    ref = (REFERENCE or {}).get("sites", {})
    return {"count": len(SITES), "villages": [
        {"site_id": s.site_id, "village": s.name, "ward": s.ward, "district": s.district,
         "state": s.state, "basin": s.basin, "lat": s.lat, "lon": s.lon,
         **{k: ref.get(s.site_id, {}).get(k) for k in
            ("elevation_m", "slope_deg", "relief_m", "trigger_mm_6h", "hist_flood_pct")},
         "hillslope_response_time_min": (
             round(response_time_minutes(ref[s.site_id]["slope_deg"]), 1)
             if s.site_id in ref else None)}
        for s in SITES.values()]}


@app.get("/flash/warning/{site_id}")
def flash_warning(site_id: str,
                  mode: str = Query("auto", pattern="^(auto|live|replay)$"),
                  at: Optional[str] = Query(None, description="ISO timestamp to replay")):
    return score_site(site_id, mode=mode, at=at)


@app.get("/flash/warnings")
def flash_warnings(mode: str = Query("auto", pattern="^(auto|live|replay)$"),
                   at: Optional[str] = Query(None),
                   min_level: Optional[str] = Query(None, description="Watch | Alert | Warning")):
    _require_ready()
    results, failures = [], []
    for site_id in SITES:
        try:
            results.append(score_site(site_id, mode=mode, at=at))
        except HTTPException as e:
            failures.append({"site_id": site_id, "error": e.detail})
    results.sort(key=lambda r: r["risk_score"], reverse=True)
    if min_level:
        order = ["Normal", "Watch", "Alert", "Warning"]
        if min_level not in order:
            raise HTTPException(400, f"min_level must be one of {order}")
        floor = order.index(min_level)
        results = [r for r in results if order.index(r["warning_level"]) >= floor]
    return {
        "issued_at": dt.datetime.now().isoformat(timespec="seconds"),
        "lead_time_hours": REFERENCE["lead_hours"],
        "counts": {lvl: sum(1 for r in results if r["warning_level"] == lvl)
                   for lvl in ("Warning", "Alert", "Watch", "Normal")},
        "warnings": results,
        "failures": failures or None,
    }


@app.post("/flash/simulate")
def flash_simulate(req: SimulateIn):
    """What-if. Replays the village's current conditions with the fields you
    override — the honest way to demonstrate a cloudburst scenario without
    claiming a cloudburst is happening."""
    return score_site(req.site_id, mode="replay", overrides=req.overrides)


@app.get("/flash/hourly/{site_id}")
def flash_hourly(site_id: str,
                 mode: str = Query("auto", pattern="^(auto|live|replay)$"),
                 hours: int = Query(72, ge=6, le=240)):
    """The last `hours` of hourly rainfall + soil moisture actually behind a
    village's current score — the real evidence trail for the 72-hour
    trajectory view. Not a redraw of the risk score; the observed/replayed
    series the score was computed from."""
    _require_ready()
    try:
        site = get_site(site_id)
    except KeyError:
        raise HTTPException(404, f"Unknown village {site_id!r}. See GET /villages.")
    hourly, mode_used, note = _hourly_for(site, mode)
    hourly = hourly.sort_values("time")
    window = hourly.tail(hours)
    return {
        "site_id": site.site_id,
        "village": site.name,
        "data_mode": mode_used,
        "note": note,
        "hours": len(window),
        "series": [
            {
                "time": row.time.isoformat(),
                "rain_mm": round(float(row.precip_mm), 2),
                "soil_0_7": round(float(row.soil_0_7), 4),
                "soil_7_28": round(float(row.soil_7_28), 4),
            }
            for row in window.itertuples()
        ],
    }


@app.post("/iot/reading")
def ingest_reading(reading: ReadingIn):
    if reading.site_id not in SITES:
        raise HTTPException(400, f"Unknown village {reading.site_id!r}. See GET /villages.")
    try:
        stored = iot_store.record_reading(
            IOT, reading.sensor_id, reading.site_id, reading.sensor_type,
            reading.value, reading.observed_at, reading.battery_pct)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"accepted": True, "reading": stored,
            "note": "Fresh readings override the gridded estimate for this village on the "
                    "next call to /flash/warning."}


@app.get("/iot/sensors")
def sensors():
    return {"sensors": iot_store.list_sensors(IOT),
            "freshness_policy_minutes": iot_store.MAX_AGE_MINUTES}


@app.get("/metrics")
def metrics():
    if METRICS is None:
        raise HTTPException(503, "Run python src/train_flash.py first.")
    return METRICS


@app.get("/model_card")
def model_card():
    path = OUTPUTS_DIR / "model_card.md"
    if not path.exists():
        raise HTTPException(404, "model_card.md not found")
    return {"model_card_markdown": path.read_text(encoding="utf-8")}


# ---- Legacy seasonal context ---------------------------------------------

@app.get("/subdivisions")
def subdivisions():
    if SEASONAL is None:
        raise HTTPException(503, "Seasonal pipeline not run. See README (optional stage).")
    return {"subdivisions": sorted(SEASONAL["regimes"]["SUBDIVISION"].unique().tolist())}


@app.get("/regime/{subdivision}")
def regime(subdivision: str):
    if SEASONAL is None:
        raise HTTPException(503, "Seasonal pipeline not run. See README (optional stage).")
    df = SEASONAL["regimes"]
    match = df[df["SUBDIVISION"].str.upper() == subdivision.upper()]
    if match.empty:
        raise HTTPException(404, f"Unknown subdivision {subdivision!r}")
    row = match.iloc[0]
    return {"subdivision": row["SUBDIVISION"], "regime_id": int(row["regime"]),
            "regime_name": row["regime_name"]}


# ---- Dashboard ------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def dashboard():
    return (HERE / "dashboard.html").read_text(encoding="utf-8")
