# How the pipeline works (one page)

```
 ┌──────────────────────┐   ┌───────────────────────┐   ┌──────────────────────────┐   ┌─────────────────────┐
 │ 1 DATA ACQUISITION    │   │ 2 EMBEDDED PROCESSING  │   │ 3 MACHINE LEARNING        │   │ 6 DECISION MAKING    │
 │ state monitor PM2.5   │   │ on each solar node:    │   │ SENSOR MODEL (1 h)        │   │ probability (Platt)  │
 │ airport weather       │──▶│ quality check          │──▶│  21 inputs: clock, PM2.5, │──▶│ alert (2 cutoffs)    │
 │ CBP truck waits       │   │ humidity correction    │   │  weather, trucks          │   │ fuzzy controller +   │
 │ upwind monitors       │   │ calibration            │   │ EARLY-WARNING (3-24 h)    │   │ supervisor -> next   │
 │ weather + air-quality │   │ hourly mean            │   │  + upwind, air-quality    │   │ sampling interval    │
 │ forecasts             │   │ 13-byte LoRa message   │   │  and weather forecasts    │   │ (1-15 min)           │
 └──────────────────────┘   └───────────────────────┘   └──────────────────────────┘   └──────────┬──────────┘
                                         ▲                                                          │ downlink
                                         └──────────────────────────────────────────────────────────┘
        4 EVALUATION: confusion matrices (TP/TN/FP/FN) + variance · 5 RESEARCH QUESTIONS · 7 DIGITAL TWIN · 8 DASHBOARD
```

| Stage | Code | Notebook | Output |
|---|---|---|---|
| 1 Data acquisition | `pm25/data_acquisition.py` | `01_data_acquisition` | `results/01_data_acquisition/` |
| 2 Embedded processing | `pm25/embedded_processing.py`, `embedded/firmware/*.c` | `02_embedded_processing` | `results/02_embedded_processing/` |
| 3 Inputs + models | `pm25/features.py`, `pm25/models.py` | `03_train_models` | `models/*.joblib`, `results/03_model_training/` |
| 4 Evaluation | `pm25/evaluation.py` | `04_evaluate_models` | `results/04_model_evaluation/` |
| 5 Research questions | `pm25/experiments.py` | `05_research_questions` | `results/05_research_questions/` |
| 5b Extra analyses (8-method benchmark, importance by horizon, 50-input model at 1 h, black carbon) | `pm25/extra_analyses.py` | `09_extra_analyses` | `results/05_research_questions/` |
| 6 Decision making | `pm25/probability.py`, `pm25/controller.py`, `pm25/energy.py`, `pm25/gateway.py` | `06_decision_making` | `results/06_decision_making/` |
| 7 Digital twin | `pm25/digital_twin.py` | `07_digital_twin` | `results/07_digital_twin/` |
| 8 Dashboard | `pm25/dashboard.py` | `08_live_dashboard` | `dashboard/` |
| all | `pm25/pipeline.py` (one function per stage), `pm25/figures.py` | `00_run_full_pipeline` | `results/figures/` |

## What happens every hour in operation
1. Each node wakes every *interval* minutes, takes a 60-s SPS30 reading and a humidity reading.
2. At the end of the hour the node quality-checks the readings, averages them, corrects for humidity, calibrates,
   and sends a 13-byte LoRa message.
3. The gateway adds the latest airport weather and truck wait and runs the **sensor model**: forecast for the next
   hour, 80 % range, probability of a high hour (≥ 20 µg/m³), alert.
4. The **controller** turns probability + battery + sun into the next sampling interval (1 minute during alerts and
   high hours, up to 15 minutes when the air is clean and the battery is low) and sends it back (1-byte downlink).
5. Every hour the **early-warning model** gives the 3, 6, 12 and 24-hour outlook using upwind monitors and forecasts.
6. The dashboard shows all of it, with a running confusion matrix of the alerts.

If airport weather is missing for 3 hours, the gateway switches to the **backup model** (PM2.5 history only).

## Testing rule (no peeking at the future)
- The test year is split into 5 consecutive blocks; each block is predicted by a model trained only on earlier hours,
  with a gap of 24 h + the horizon.
- Leaf size, probability calibration and alert cutoffs are chosen inside the training period.
- Results are pooled over the blocks; **variance** is reported across blocks and by block bootstrap.
- The 2026 forward test uses the final models frozen after training on 2024-2025.
