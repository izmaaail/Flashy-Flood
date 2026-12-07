# Demo runbook — for the judging round

Everything here assumes Windows PowerShell, since that's where this is being
run. Adjust slashes on mac/Linux.

---

## The night before (do NOT skip this)

The fetch step needs internet and takes several minutes. Venue wifi fails.
Run the whole pipeline at home so the trained model and the full data archive
are already sitting on disk, and the demo then runs entirely offline.

```powershell
cd varun-ml
pip install -r requirements.txt
make flash
```

or, without `make`:

```powershell
python src\fetch_hilly.py
python src\prepare_flash.py
python src\train_flash.py
```

Then verify the exact thing the judges will see:

```powershell
pytest tests\ -v
python -c "import sys; sys.path.insert(0,'src'); import serve; print(serve.health())"
```

You want `pytest` green and `'status': 'ok'`. If health says `degraded`, the
artifacts didn't build — fix it now, not at the table.

**Write your headline numbers on a sticky note** from
`outputs\model_card.md` (section 4): PR-AUC and its lift over the base rate,
recall at the operating point, and the cold-start PR-AUC. You will be asked
for these and reading them off a screen looks like you don't know them.

---

## Starting the demo (30 seconds)

```powershell
cd src
uvicorn serve:app --port 8000
```

Open `http://localhost:8000`. Set **Data mode → Archive replay (offline safe)**
before you present. It never touches the network and it never fails in front of
a judge. Only switch to *Auto* if you're confident in the venue wifi and want to
show live data.

Keep a second PowerShell window open at the repo root for the IoT simulator.

---

## The five-minute script

**1 · The problem, in one sentence (20 s).**
"Hill communities get minutes of warning, not hours. Rainfall alone doesn't
tell you whether water will run off a hillside — soil saturation and slope do.
So we combined five sources and we warn per village, not per state."

**2 · The dashboard (60 s).**
Point at the map. 26 real villages — Joshimath, Kedarnath, Lachen, Sohra.
Point at the counts strip: how many are at each warning level right now.
Click one village. Walk the detail panel: the four risk components with their
weights, the local trigger depth, and the **recommended action** — this is what
a district officer reads.

**3 · The line that lands (20 s).**
Point at *hillslope response time — about 11 minutes*.
"Once the rain falls, the water is here in eleven minutes. That's why the
warning has to come from a 24-hour forecast horizon, not from a river gauge."

**4 · The cloudburst scenario (40 s).**
Click **Simulate cloudburst on selected village**. Watch it escalate to
Warning and the recommended action change to evacuation.
Say clearly: "That's a what-if, not an observation — the API labels it as a
scenario." Judges notice when you volunteer that.

**5 · The IoT path (60 s).**
In the second window:

```powershell
python scripts\simulate_iot.py --site UK_JOSHIMATH --storm
```

Refresh the dashboard. Show the **IoT overrides** line in the detail panel:
the rainfall fields now say `iot_rain_gauge` instead of coming from the grid.
"We don't have sensors deployed. What we've built is the part that has to
exist before sensors are worth buying: the contract, the persistence, the
freshness policy — a reading older than 90 minutes is shown but refused."

**6 · The honesty slide, which is the actual differentiator (90 s).**
Open `http://localhost:8000/metrics` or `outputs\model_card.md`.

- "Base rate is about 2%. So we never quote accuracy — predicting 'no flood'
  always would score 98%."
- "We compare against a rule a district officer could apply with a rain gauge
  and no computer. If we don't beat it, the script prints that."
- "And this number" — cold-start PR-AUC — "is skill when *no rain has fallen
  yet*. Anything else is just a rain gauge with extra steps."
- "Our label is a rainfall hazard proxy, not observed floods, because no free
  per-village flood register exists. Give us SDRF call-out logs and it's a
  one-column change."

Stop there. That last minute is worth more than any feature you could add.

---

## Questions you will be asked, and the honest answer

**"Is this real data or did you generate it?"**
Real. ERA5-Land reanalysis through Open-Meteo, Copernicus DEM for terrain, and
the India Flood Inventory from a 2021 *Nat Hazards* paper. Free, no API key —
`src/fetch_hilly.py` pulls it live and you can re-run it right now.

**"What's your accuracy?"**
Deliberately not our headline — it's a 2% base rate, so "never warn" scores
98%. Recall at our operating point and PR-AUC lift over the base rate are the
numbers, and they're in the model card.

**"How do you know it isn't just detecting rain that's already falling?"**
We measured exactly that. The cold-start subset re-runs every metric on times
with under 1 mm in the previous three hours. [Quote your number.]

**"Isn't 9 km resolution too coarse for a village?"**
Yes, for cloudbursts, and we say so in the model card. That's the specific gap
the IoT gauge layer fills, which is why the override logic is built and tested
rather than sketched.

**"Would this have caught the Sikkim 2023 Teesta flood?"**
No — that was a glacial-lake outburst, not a rainfall event. No rainfall model
would have. Lake-level monitoring is a different system and we don't claim it.
*(Saying this costs you nothing and buys a lot of credibility.)*

**"Where's the slope stability model?"**
We compute slope and local relief from the DEM and use them as susceptibility
inputs. We do not claim a geotechnical slope-stability model — that needs soil
profiles and shear-strength data we don't have.

**"Why not deep learning?"**
Hundreds of thousands of rows, tabular, rare-event, and the output feeds an
evacuation decision, so calibration matters more than capacity. Gradient
boosting is better calibrated here and trains in seconds. We'd revisit with
radar imagery, which is genuinely spatial.

---

## If something breaks

| Symptom | Fix |
|---|---|
| Dashboard says artifacts missing | `python src\train_flash.py` — the model wasn't built |
| `/health` returns `degraded` | Read `load_errors` in the response; it names the missing file |
| Live mode hangs or errors | Switch Data mode to **Archive replay**; say "we default to the offline archive so the demo never depends on venue wifi" — this reads as design, because it is |
| `uvicorn` not found | `pip install -r requirements.txt` |
| Port 8000 busy | `uvicorn serve:app --port 8001` and open that port |
| Simulator says API not reachable | It talks to `127.0.0.1:8000`; make sure the server window is still running |
