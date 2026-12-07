# Model Card — Flash-Flood Early Warning for Hilly Regions

**Problem statement:** SIH 2026, PS 26192 — *Flash Flood Prediction System for
Hilly Regions using Multi-Source Data*. Ministry of Home Affairs, NDRF / DM
Division.

This document exists so that a judge, a district officer, or whoever
maintains this next can find out exactly what the system does, how well it
actually performs, and — most importantly — where it should not be trusted.
The results section is written by `train_flash.py` on every run, so it cannot
silently go stale.

---

## 1. What the system predicts, stated precisely

For each of 26 named hill villages, every 3 hours:

> **The probability that this village records a 6-hour rainfall burst above
> its own local flash-flood triggering depth, at some point in the next 24
> hours** — and a composite 0-100 risk score that combines that probability
> with how saturated the ground already is, how steep and high-relief the
> catchment is, and how much of the district has historically flooded.

### The honest part: this is a hazard proxy, not an observed-flood label

There is no free, public, per-village register of observed flash floods in
the Indian hills with usable timestamps. We looked. Inventing one, or
scraping news reports into something that looks like ground truth, would let
this project report a large number that means nothing.

So the target is an explicitly-named **rainfall-based hazard proxy**: a short,
intense burst on a steep catchment is the accepted meteorological trigger for
flash flooding in hill terrain, so predicting the trigger is genuinely useful
— but the model is telling you *conditions are lining up*, not *a flood
happened*. Those are different claims and the system says which one it is
making, everywhere it makes it.

**The upgrade path is real and specific.** SDRF call-out logs, NDRF deployment
records, or district disaster-office incident registers drop into this
pipeline as a replacement label column. Nothing else changes — features,
split, serving layer, dashboard all stay. That swap is the single
highest-value improvement available and it needs a data-sharing agreement,
not more code.

### The trigger depth is per-village, by design

40 mm in six hours is an ordinary afternoon in Sohra and a serious event in
Leh. Each village's threshold is the 99.5th percentile of *its own* 6-hour
rainfall over the training years, floored at 20 mm/6 h. A single national
threshold would be wrong almost everywhere. Per-village thresholds are
printed by `prepare_flash.py` and stored in `models/flash_reference.json`.

---

## 2. The five data sources, and what each is really worth

| # | Source | What it gives | Honest limitation |
|---|---|---|---|
| 1 | **Rainfall** — ECMWF ERA5-Land hourly precipitation via Open-Meteo | The trigger variable | ~9 km grid reanalysis, not a gauge in the village. It will under-represent very localised cloudbursts, which is exactly the event type that matters most. |
| 2 | **Soil moisture** — ERA5-Land 0-7 cm and 7-28 cm volumetric water | Whether rain runs off or soaks in | Modelled, not probed. Same grid-resolution caveat. |
| 3 | **Terrain** — Copernicus DEM GLO-90 via the Open-Meteo Elevation API | Slope and local relief per village, by central differences over a 3x3 grid ~1 km apart | A gradient from a 90 m DEM is not a geotechnical slope-stability assessment. It captures *how fast runoff concentrates*, not whether a particular hillside will fail. |
| 4 | **Historical disaster data** — India Flood Inventory (Saharia et al., *Nat Hazards* 108, 619-633, 2021) | District-level satellite-observed flooded-area share | District resolution, and the 2021 vintage predates several district reorganisations. Unmatched districts keep a missing value rather than a guessed one. |
| 5 | **IoT sensors** — rain gauge, soil probe, stream stage | Ground truth that overrides the grid | **We have no deployed sensors.** What exists is the full ingestion path: HTTP contract, persistence, freshness policy, override logic, and a simulator that speaks the same protocol. That is the part a deployment actually needs built; the hardware is a procurement question, not a software one. |

All five are free or already in the repository. No API keys, no paywalls, no
licence that stops anyone re-running this.

---

## 3. Method

* **Model:** `HistGradientBoostingClassifier` (scikit-learn). Chosen for native
  missing-value handling — unavoidable with multi-source sensor data — fast
  training on hundreds of thousands of rows, and better-calibrated
  probabilities than a random forest. Calibration matters here because the
  output feeds an evacuation decision.
* **Split:** time-based. The most recent 25% of calendar years are held out
  entirely. A random split would be meaningless — consecutive 3-hourly issue
  times from the same storm would land on both sides of it.
* **No leakage, and it is tested.** Every fitted quantity — the trigger
  threshold, the soil-wetness reference distribution — is computed on training
  years only. `test_label_window_is_strictly_in_the_future` and
  `test_features_at_ignores_everything_after_the_issue_time` pin this down; if
  either breaks, every number below is void.
* **Two thresholds, not one.** A sensitive cut (80% recall target) rings the
  bell, because a missed flash flood costs lives and a false alarm costs an
  evening. A balanced cut anchors the 0-100 risk score, so the dashboard is
  not permanently orange. Both are calibrated on a **validation year** carved
  out of the training period — never on the held-out years, and never
  in-sample.

---

## 4. Results

<!-- FLASH_METRICS_START -->
Trained on 2016-2023 (607,152 issue times), evaluated on
**held-out years 2024-2026** (202,384 issue times). Warning horizon
24 h.

| Metric | Value |
|---|---|
| Event base rate (the chance line) | 2.04% |
| PR-AUC (average precision) | **0.355** (17.43x the base rate) |
| ROC-AUC | 0.890 |
| Brier score | 0.0158 |
| Recall at the shipped operating point | **78.4%** (3,231 of 4,122 events) |
| Precision at the same point | 8.4% |
| Events missed | 891 |
| **Cold start** (<1 mm in last 3 h) PR-AUC | 0.041 vs 0.81% base rate (5.04x) |
| **Cold start** recall / precision | 48.4% / 3.7% |
| Hand-rule baseline (24 h rain >= 6 h trigger) | recall 42.8%, precision 18.9% |
| Model precision at the hand rule's recall | 26.8% (best case) |
| Worst three villages by recall | HP_RECKONGPEO 29%, SK_LACHEN 54%, UK_JOSHIMATH 65% |

**Verdict from this run:** At matched recall the model is more precise than the hand rule, so the soil, terrain and history layers are earning their place.

Plots: `outputs/flash_pr_curve.png`, `outputs/flash_reliability.png`,
`outputs/flash_feature_importance.png`. Full JSON: `models/flash_metrics.json`.
<!-- FLASH_METRICS_END -->

### How to read these numbers

* **Accuracy is not reported as a headline, on purpose.** This is a rare-event
  problem: "predict no flood, always" scores around 97% and saves nobody.
  PR-AUC against the base rate is the honest measure.
* **The cold-start number is the one that matters.** A model can look skilful
  simply by noticing that heavy rain is already falling — that is a rain
  gauge, not a warning system. The cold-start rows recompute everything on
  issue times with under 1 mm of rain in the previous three hours, where any
  skill has to come from soil state, antecedent wetness, terrain and season.
  Quote that number when someone asks whether the system warns *before* the
  rain.
* **The hand-rule baseline is not decoration.** The model is compared against
  a rule a district officer could apply with a rain gauge and no computer. If
  the model does not beat it at matched recall, the script says so in plain
  language and the honest recommendation is to ship the rule.
* **Per-village recall is reported for the worst performers.** A system that
  claims to be hyper-local has to show per-village evidence, not a national
  average that hides the villages it fails.

---

## 5. Where this must not be trusted

1. **It is not an operational warning system.** It is a working prototype on
   reanalysis data. An operational deployment needs IMD AWS/ARG gauge feeds,
   Doppler radar, and a state disaster authority owning the decision to warn.
2. **It does not model landslides or GLOFs.** The Sikkim 2023 Teesta disaster
   was a glacial-lake outburst; no amount of rainfall modelling would have
   caught it. Lake-level monitoring and dam-break modelling are a separate
   system. This one will not warn you about them and does not claim to.
3. **Cloudbursts are its hardest case.** A 9 km grid cell averages away the
   convective core that produces them. This is precisely where the IoT gauge
   layer earns its keep, and precisely why the sensor override was built.
4. **The risk-index weights are a judgement, not a finding.** They are written
   down in `src/risk_index.py` in the open so they can be argued with. They
   were not learned, because there is nothing to learn them from — see §1.
5. **Response time is indicative.** The Kirpich estimate over a 2 km DEM
   window gives an order of magnitude, not a calibrated catchment model. It
   is there to make one point concrete: on a steep hillslope the water
   arrives in tens of minutes, so lead time has to come from the forecast.

---

## 6. Appendix — the seasonal context models (optional pipeline)

The repository also carries an earlier, separate seasonal pipeline over the 36
IMD meteorological subdivisions: a RandomForest monsoon-outlook classifier and
a KMeans rainfall-regime clustering. It answers a different question on a
different timescale — *what kind of monsoon season is this shaping up to be* —
and it is kept because that context is useful for pre-positioning resources
months ahead, not hours.

Two things worth knowing about it:

* The supervised seasonal task has **weak skill**, close to the chance
  baseline. Forecasting monsoon severity a season ahead from antecedent
  rainfall alone is a well-documented difficulty in Indian meteorology;
  operational forecasters use sea-surface temperature and atmospheric indices
  that are not in this dataset. That result is reported rather than hidden.
* The unsupervised regime clustering is where the signal in that dataset is
  genuinely strong, and it reproduces established Indian climatology.

Run it with `make seasonal`.

### Seasonal classifier results (auto-updated by `train_model.py`)

<!-- METRICS_START -->
Run `make seasonal` to populate this section.
<!-- METRICS_END -->

---

**Data attribution:** Open-Meteo (open-meteo.com), serving ECMWF ERA5 /
ERA5-Land reanalysis and Copernicus DEM GLO-90 — free, no key, CC-BY 4.0.
India Flood Inventory — Saharia, M., Jain, A., Baishya, R.R. et al., *"India
flood inventory: creation of a multi-source national geospatial database to
facilitate comprehensive flood research."* Nat Hazards 108, 619-633 (2021).
