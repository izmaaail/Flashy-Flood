# FloodSense AIML — Flash-Flood Early Warning for Hilly Regions

**SIH 2026 · Problem Statement 26192 · Ministry of Home Affairs (NDRF, DM Division)**

Village-level flash-flood warnings for 26 named settlements across Uttarakhand,
Himachal Pradesh, Jammu & Kashmir, Ladakh, Sikkim and the North-East hill
states — built from five data sources, with a trained model, an honest
evaluation, a served API, a control-room dashboard, and an IoT ingestion path.

This is the merged project: the real ML/data backend (`varun-ml`) plus the
ten interactive dashboard modules originally prototyped as a separate React
app (`FloodSense-India-Dashboard`), combined into **one AI/ML project with one
server and one dashboard** — `src/dashboard.html`, served at `/`. There is no
separate frontend build step, no mock data and no second server: every one of
the 11 tabs below calls the real FastAPI backend (or a clearly-labelled,
disclosed client-side formula over real backend output) and produces its own
output from whatever input you give it.

## The 11 interactive tabs (`src/dashboard.html`)

| # | Tab | What input drives it | What real output it produces |
|---|---|---|---|
| 1 | **Risk atlas** | click a village on the map/table | live risk score, warning level, full component breakdown — `GET /flash/warnings` |
| 2 | **Live pulse** | "Pull live reading" button | current rainfall/soil pulled straight from Open-Meteo for that village — `GET /flash/warning/{id}?mode=live` |
| 3 | **Risk composer** | sliders / scenario chips (rain, soil) | a real forward pass through the trained model with your overrides — `POST /flash/simulate` |
| 4 | **72-hour evidence** | "Load real 72h series" | the actual observed/replayed hourly rainfall & soil trail the score was computed from — `GET /flash/hourly/{id}` (new endpoint) |
| 5 | **Response center** | checklist ticks | an auto-built, printable/shareable incident brief from the live risk record |
| 6 | **Crowd reports** | report type + value | ingested through the same sensor pipeline as a real gauge — `POST /iot/reading` — and genuinely overrides the next score |
| 7 | **Resource planner** | boats/shelters/teams sliders | a table redistributing resources across all villages, proportional to each village's live risk score |
| 8 | **Impact calculator** | editable cost/hours/household assumptions | cost saved, hours saved, people reached — computed live with a disclosed formula |
| 9 | **Idea lab** | a typed question / a new idea | an answer matched against this project's own model card and docs, plus a persistent (per-browser) upvotable roadmap wall |
| 10 | **Compare villages** | click a column header | all villages sorted live by risk, rain, soil, historical exposure or response time |
| 11 | **System & model** | — | held-out metrics, IoT sensor log, full village registry and the raw model card, all pulled live from the API |

Tabs 1–6 and 11 call real backend endpoints. Tabs 7–9 compute their output
client-side, in the open, over the real risk scores tabs 1–6 already fetched
— every formula is shown in the UI, nothing is a static mock.

**Read `outputs/model_card.md` first.** It states precisely what the system
predicts, how well it does it on held-out years, and where it must not be
trusted. Its results section is rewritten by the training script on every run,
so it cannot go stale.

---

## What actually runs

```
5 data sources  ->  features  ->  trained model  ->  risk index  ->  warning + action
                                        |
                                   IoT overrides
```

| Layer | What it is | Where |
|---|---|---|
| **Rainfall** | Hourly precipitation, ECMWF ERA5-Land via Open-Meteo. Free, no API key. | `src/fetch_hilly.py` |
| **Soil moisture** | Hourly volumetric water at 0–7 cm and 7–28 cm. Decides whether rain runs off or soaks in. | `src/fetch_hilly.py` |
| **Slope / terrain** | Slope and local relief per village, central differences over a 3×3 elevation grid from Copernicus DEM GLO-90. | `src/fetch_hilly.py` |
| **Historical disaster data** | India Flood Inventory (Saharia et al., *Nat Hazards* 108, 619–633, 2021), joined by district. | `data/raw/district_flooded_area.csv` |
| **IoT sensors** | Rain gauge, soil probe, stream stage. Ingestion, persistence, freshness policy, and override logic — with a simulator that speaks the same protocol. | `src/iot_store.py`, `scripts/simulate_iot.py` |
| **Model** | `HistGradientBoostingClassifier`, time-split, leakage-tested, two calibrated thresholds. | `src/train_flash.py` |
| **Risk index** | Transparent weighted combination of model probability, saturation, terrain and history → 0–100 score, warning level, recommended action. | `src/risk_index.py` |
| **API + dashboard** | FastAPI service and an 11-tab, single-page control room that needs no CDN and works offline. | `src/serve.py`, `src/dashboard.html` |

## Run it

```bash
pip install -r requirements.txt
# on Debian/Ubuntu without a venv: add --break-system-packages
```

```bash
make flash      # fetch -> features -> train  (~10 min, needs internet, no API key)
make serve      # then open http://localhost:8000
```

Or step by step:

```bash
python src/fetch_hilly.py     # rainfall + soil moisture + terrain, 26 villages
python src/prepare_flash.py   # features and labels, leakage-free by construction
python src/train_flash.py     # train, evaluate, rewrite the model card
cd src && uvicorn serve:app --reload --port 8000
```

`make test` runs the suite. `make demo` is a one-line check that everything a
judge will see actually works.

### Try the API

```bash
curl http://localhost:8000/health
curl http://localhost:8000/villages
curl "http://localhost:8000/flash/warnings?mode=replay"
curl http://localhost:8000/flash/warning/UK_JOSHIMATH
curl "http://localhost:8000/flash/hourly/UK_JOSHIMATH?hours=72&mode=replay"

# a cloudburst what-if (explicitly a scenario, not an observation)
curl -X POST http://localhost:8000/flash/simulate \
  -H "Content-Type: application/json" \
  -d '{"site_id":"SK_LACHEN","overrides":{"rain_6h":95,"soil_wetness_pct":97}}'

# an IoT rain-gauge reading; the next warning call uses it instead of the grid
curl -X POST http://localhost:8000/iot/reading \
  -H "Content-Type: application/json" \
  -d '{"sensor_id":"UK-JOSH-RG-01","site_id":"UK_JOSHIMATH",
       "sensor_type":"rain_gauge","value":85,"battery_pct":74}'
```

Interactive docs at `http://localhost:8000/docs`. Held-out metrics, unedited,
at `http://localhost:8000/metrics`.

### Simulate a storm during the demo

```bash
python scripts/simulate_iot.py --site UK_JOSHIMATH --storm
```

Ramps one village from drizzle to cloudburst over about two minutes while the
dashboard climbs Normal → Watch → Alert → Warning.

## Project structure

```
src/
  hill_sites.py      the 26-village registry — the single source of truth
  common.py          the one train/test split rule the whole repo obeys
  fetch_hilly.py     stage 0: rainfall + soil moisture + terrain
  prepare_flash.py   stage 1: features and the hazard label
  train_flash.py     stage 2: training, evaluation, model-card update
  risk_index.py      probability -> 0-100 risk -> warning level -> action
  iot_store.py       sensor ingestion, freshness policy, overrides
  nowcast.py         live / replay condition assembly for serving
  serve.py           FastAPI service
  dashboard.html     the control room (no CDN, works offline)
scripts/
  simulate_iot.py    a stand-in sensor field for demos
tests/               offline test suite, including the leakage invariants
outputs/model_card.md  what it does, how well, and where not to trust it
```

Plus an optional seasonal pipeline (`make seasonal`) — a monsoon-outlook
classifier and rainfall-regime clustering over the 36 IMD subdivisions. It
answers a slower question (*what kind of season is this*) and is kept for
pre-positioning context. Its honest finding, that the supervised seasonal task
has weak skill, is reported in the model card rather than hidden.

## Three things this project does that are easy to skip

**The evaluation is built to fail loudly.** Accuracy is never the headline —
for a ~2% base rate, "no flood, always" scores 98%. What is reported instead
is PR-AUC against the base rate, per-village recall for the *worst* villages,
and a comparison against a rule a district officer could apply with a rain
gauge and no computer. If the model doesn't beat that rule, the script says so
in plain language.

**Cold-start skill is measured separately.** A model can look excellent simply
by noticing that heavy rain is already falling — that is a rain gauge, not a
warning. So everything is recomputed on issue times with under 1 mm of rain in
the previous three hours, where any skill has to come from soil state,
antecedent wetness, terrain and season. That number is the one worth quoting.

**The label is named for what it is.** There is no free per-village register of
observed flash floods in India, so the target is an explicit rainfall-based
*hazard proxy*, documented as such everywhere. Real SDRF or district incident
logs drop into the same pipeline as a replacement label column and nothing
else changes.

## Attribution

Open-Meteo (open-meteo.com), serving ECMWF ERA5-Land reanalysis and Copernicus
DEM GLO-90 — free, no key, CC-BY 4.0. India Flood Inventory — Saharia, M.,
Jain, A., Baishya, R.R. et al., *"India flood inventory: creation of a
multi-source national geospatial database to facilitate comprehensive flood
research."* Nat Hazards 108, 619–633 (2021).

The 11-tab dashboard layout was merged in from a separate FloodSense India
dashboard concept (originally a standalone Vite + React prototype with ten
mocked-data modules). That prototype's module ideas — risk composer, 72-hour
evidence view, response action center, crowd reports, resource planner,
impact calculator, idea lab, sortable comparison table — are reimplemented
here as vanilla JS/SVG wired directly to this repo's own FastAPI backend, so
every module now runs on the real trained model and real risk index instead
of seeded/mock numbers.
