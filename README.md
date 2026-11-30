# Border PM2.5 Forecasting at the World Trade Bridge (Laredo, TX)

**TAMIU · COAS · Senior Design · Fall 2026**
Michael Torres · Armando Leija · David Benitez · Alex Rodriguez · Brandon Villegas · Roberto Rodriguez III
Advisors: Dr. Bakhita Salman · Dr. Ruben Dominguez

A solar-powered PM2.5 sensor network for the World Trade Bridge with two machine-learning models:
a **sensor model** that forecasts the next hour and tells each sensor how often to sample (to save energy), and an
**early-warning model** that forecasts 3, 6, 12 and 24 hours ahead.

**Research questions**
- **RQ1:** does truck traffic improve the PM2.5 forecast?
- **RQ2:** does adaptive (forecast-driven) sampling save energy while still catching high-pollution hours?

---

## The pipeline

```
1 DATA ACQUISITION ─▶ 2 EMBEDDED PROCESSING ─▶ 3 MACHINE LEARNING ─▶ 6 DECISION MAKING ─▶ 8 LIVE DASHBOARD
  state monitor,         on each node: quality     sensor model (1 h)      probability, alert,      World Trade Bridge,
  airport weather,       check, humidity fix,      early-warning model     sampling controller      updates every hour
  CBP truck waits,       calibration, 13-byte      (3-24 h)                (fuzzy + supervisor)
  upwind monitors,       LoRa message
  forecasts
                         4 EVALUATION (confusion matrices + variance) · 5 RESEARCH-QUESTION TESTS · 7 DIGITAL TWIN
```
Details: [`docs/PIPELINE.md`](docs/PIPELINE.md). All results: [`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md).

## Folders

| Folder | What is inside |
|---|---|
| `notebooks/` | **Databricks notebooks, one per stage** (`00_run_full_pipeline` runs everything) |
| `pm25/` | The Python package: one module per stage (see the table below) |
| `embedded/` | Node firmware library in C (`node_processing.c`, unit-tested against Python) + ESP32 loop template |
| `data/` | All input data, organised by source ([`data/README.md`](data/README.md)) |
| `models/` | Trained models: `sensor_model_1h.joblib`, `early_warning_model.joblib`, `early_warning_model_no_upwind.joblib` |
| `results/` | Every table, one folder per stage, and `results/figures/` (20 figures) |
| `dashboard/` | `wtb_live_dashboard.html` (open in any browser) + `live_feed.json` |
| `docs/` | Pipeline, live data contract, next semester |
| `tests/` | 16 automated checks (`python -m pytest -q tests/`), including a data-leakage check |

| Stage | Module | Notebook |
|---|---|---|
| 1 Data acquisition | `data_acquisition.py` | `01_data_acquisition` |
| 2 Embedded processing | `embedded_processing.py` + `embedded/firmware/` | `02_embedded_processing` |
| 3 Model inputs + training | `features.py`, `models.py` | `03_train_models` |
| 4 Evaluation (TP / TN / FP / FN + variance) | `evaluation.py` | `04_evaluate_models` |
| 5 Research-question tests | `experiments.py` | `05_research_questions` |
| 5b Extra analyses (final presentation) | `extra_analyses.py` | `09_extra_analyses` |
| 6 Decision making | `probability.py`, `controller.py`, `energy.py`, `gateway.py` | `06_decision_making` |
| 7 Digital twin | `digital_twin.py` | `07_digital_twin` |
| 8 Dashboard | `dashboard.py` | `08_live_dashboard` |
| (all) | `pipeline.py`, `figures.py`, `report.py`, `config.py` | `00_run_full_pipeline` |

## How to run

### Push to GitHub
```
cd WTB_PM25_Forecasting
git init
git add .
git commit -m "WTB PM2.5 forecasting: final version"
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```
`.gitignore` keeps out caches, quick-check folders and secret files. Never commit an API key (use Databricks secrets or
an environment variable). Every file is under GitHub's 100 MB limit (largest: `models/early_warning_model.joblib`, 36 MB).
Then in Databricks: **Workspace → Create → Git folder** with the repository URL, and open the notebooks (Option B below).

### In Databricks
**Option A (simplest).** Upload `WTB_PM25_Forecasting.zip` to a Volume (Catalog → your schema → Create → Volume →
*Upload to this volume*). Import `notebooks/00_run_full_pipeline.py` (Workspace → Import → File), set
`ZIP_PATH = "/Volumes/<catalog>/<schema>/<volume>/WTB_PM25_Forecasting.zip"` in its setup cell and **Run all**.
Set `SAVE_TO` to a Volume folder to keep the results.

**Option B (step by step).** Put the whole folder in your Workspace (Git folder, or Workspace → Import the zip) and
open the notebooks in order 01 → 08. Each notebook finds the project folder by itself.

Runtime on a 2-core cluster: training ~10 min, evaluation ~40 min, decision + twin + dashboard ~10 min.
Research-question tests: stored results + a quick check by default; `RUN_FULL_TESTS = True` re-runs them all (~2.5 h).

### On a laptop
```
pip install -r requirements.txt
python run_pipeline.py                 # every stage
python run_pipeline.py --stages 6 7 8  # only some stages
python run_pipeline.py --extra         # the extra analyses (8-method benchmark, importance, black carbon)
python -m pytest -q tests/             # checks
open dashboard/wtb_live_dashboard.html # the dashboard
```

## Headline results

See [`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md) for every number with its variance and 95 % interval.

| Question | Result |
|---|---|
| **Sensor model, 1 h ahead** (2025 test) | Forecast error **3.62 µg/m³ vs 4.03** for "same as now" (10 % smaller, significant). Confusion matrix: **TP 542 · FN 177 · FP 270 · TN 5,781** → recall 75 % (SD 17 points across the year), false-alarm rate 4.5 %, F1 0.71. Catches **37 % of early warnings** (air still clean, high next hour); "same as now" catches none. |
| **Same model on unseen fall 2026** | Error **3.34 vs 3.98** (16 % smaller); recall **83 % vs 69 %**; TP 69 · FN 14 · FP 33 · TN 1,462. |
| **Early-warning model, 3 / 6 / 12 / 24 h** | Error 4.52 / 5.07 / 5.47 / 5.68 vs 5.47 / 6.71 / 7.81 / 7.50 for "same as now" (**17 / 25 / 30 / 24 % smaller**); R² 0.63 / 0.54 / 0.46 / 0.42. Alerts are careful: precision 66-82 %, false-alarm rate ≤ 3.6 %, recall 31-60 %. |
| **Three crossings** | The model beats "same as now" at the World Trade Bridge, the Peace Bridge and Pacific Highway. |
| **RQ1: trucks** | Across 25 tests (5 input sets × 5 horizons) trucks changed the error by **at most 0.043 µg/m³ (0.7 %)**; real truck counts at two other bridges gave the same answer. The clock explains **86-87 %** of hourly truck counts, so the time inputs already carry the truck schedule. At the Peace Bridge, trucks do add a small local layer of their own (+0.92 µg/m³ on weekdays, +0.75 per 100 trucks/hour, near-road minus background monitor). Idling trucks (Little's law: trucks/h × wait, ÷ wind speed, wind from the plaza) add **~0.2 µg/m³ on average and ~0.6–1.3 µg/m³ (5–11 % of near-road PM2.5) on busy weekdays downwind**, but still no forecast skill. Trucks are kept in both models (they never made the forecast worse). |
| **RQ2: energy** | The final controller (fuzzy + supervisor) uses **72 % less energy** than sampling every minute (2025) and **78 % less** in fall 2026, while sampling **88 % / 87 %** of high hours every ≤ 2 minutes. |
| **Best extra data** | Upwind monitors (Rio Grande Valley) + air-quality forecast: 8 % smaller error at 6 h, 12 % at 12 h. Weather forecast: up to 6 % (issued the day before). Satellite smoke maps and rain: no gain. |
| **Model choice (8 methods)** | Random Forest + Gradient Boosting has the lowest error (3.62 vs 3.63-3.67 for LightGBM / XGBoost / their mix, 3.69 neural net, 3.73 Ridge, 3.89 SVR, 4.41 KNN) and holds up best with only ~4 months of training (7 % better than persistence vs 3-4 % for LightGBM and XGBoost). |
| **Three models, every horizon** | At 1 h the 21-, 50- and 56-input models are all ~10-11 % better than persistence (3.62 / 3.57 / 3.57 vs 4.03); at 12 h the 21-input model is 19 % better and the 50/56-input models 30 %. The 6 extra inputs of the 56-input model add almost nothing. |
| **What drives the forecast** | Current PM2.5: 89 % of the skill at 1 h, 14 % at 24 h. Upwind monitors lead at 6 h (43 %); Copernicus + day-ahead weather carry ~74 % at 24 h. Trucks ≤ 1 %. |
| **Black carbon (Peace Bridge)** | Black carbon follows trucks far more than PM2.5 (18 % vs 0.4 % of its variation explained) but trucks still add no forecast skill; a diesel marker is for measuring truck impact, not forecasting. |
| **Digital twin** | 3 nodes, 45 days of fall 2026, no battery brown-outs; calibration cuts the simulated sensor error ~10×; ~97 % of messages received. |

How to read the confusion matrix: **TP** = alert and the hour was high (caught), **FN** = no alert but the hour was high (missed), **FP** = alert but the hour was not high (false alarm), **TN** = no alert and not high. Variance is reported two ways: across the 5 test blocks of the year and by block bootstrap (95 % intervals).

## Data sources
TCEQ CAMS 313 / EPA AirData (PM2.5), Iowa Environmental Mesonet (Laredo airport weather and clouds), U.S. CBP Border
Wait Times, Open-Meteo (archived weather forecasts), Copernicus CAMS (air-quality forecast), NOAA HMS (smoke), NREL
PVWatts (solar), NYSDEC / Peace Bridge Authority (Buffalo), Washington Ecology / Cascade Gateway (Blaine).
