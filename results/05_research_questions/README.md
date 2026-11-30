# Research-question tests (stage 5)

| Folder | Question | Code |
|---|---|---|
| `rq1_traffic_with_without_trucks/` | RQ1: do truck inputs improve the forecast? Every input set × 1/3/6/12/24 h, with and without trucks | `experiments.traffic_with_without` |
| `rq1_trucks_follow_the_clock/` | How much of the hourly truck count the clock alone explains (real counts, 2 bridges) | `experiments.trucks_follow_the_clock` |
| `rq1_trucks_local_layer_peace_bridge/` | Do trucks raise the bridge's OWN pollution? Near-road minus background monitor at the Peace Bridge | `experiments.trucks_local_layer` |
| `rq1_trucks_idling_physics/` | How many µg/m³ do IDLING trucks add? Little's law (arrival rate × wait) ÷ wind speed × wind-from-plaza, fitted to the Peace Bridge local layer; and whether this physics input helps the 1 h forecast at Peace Bridge and Pacific Highway | `experiments.trucks_idling_physics` |
| `all_inputs_every_horizon/` | Every realistic source in ONE model (56 inputs) at 1, 3, 6, 12, 24 h vs the 21-input sensor model and persistence, with TP/FN/FP/TN and recall spread across rounds | `experiments.all_inputs_every_horizon` |
| `forecast_horizons_three_bridges/` | How far ahead the model is useful (1-24 h) at the three bridges | `experiments.forecast_horizons` |
| `weather_inputs/` | Which weather inputs matter, and when | `experiments.weather_inputs` |
| `perfect_weather_forecast/` | Upper bound: the model is told the weather that really happened | `experiments.perfect_weather_forecast` |
| `extra_data_sources/` | Rain, pressure, mixing height, satellite smoke, weather forecasts | `experiments.extra_data_sources` |
| `upwind_monitors_and_air_quality_forecast/` | Upwind PM2.5 monitors and the CAMS air-quality forecast | `experiments.upwind_and_air_quality` |
| `model_comparison_svm/` | Support Vector Machine vs Random Forest + Gradient Boosting | `experiments.model_comparison_svm` |

Cross-bridge truck tests with confusion matrices are in `results/04_model_evaluation/peace_bridge_1h/` and `pacific_highway_1h/`.

**How these tables were made.** All tests use the protocol of `pm25/evaluation.py` (5 time-ordered test blocks,
training on earlier hours only, paired block bootstrap). The full runs take about 2.5 hours on 2 CPU cores. `rq1_trucks_follow_the_clock`,
`rq1_trucks_local_layer_peace_bridge`, `rq1_trucks_idling_physics`, `all_inputs_every_horizon` and `model_comparison_svm` were produced by the packaged code as it stands; the other
tables come from the full development runs of the same tests (15 Nov 2026). In `extra_data_sources`,
`upwind_monitors_and_air_quality_forecast`, `perfect_weather_forecast` and `weather_inputs` the reference model is the 19
environmental inputs (the runs were made before the two truck inputs were added; trucks change these errors by less than
1 %, see `rq1_traffic_with_without_trucks`). To regenerate everything with the packaged code, run notebook 05 with
`RUN_FULL_TESTS = True` (numbers can differ in the last decimal; those runs also add a few columns, such as R², that the
development tables do not have). A quick run (`RUN_FULL_TESTS = False`) writes to `_quick_check/` and only checks that the
code works.

Reading the tables: `change_vs_reference` < 0 means a smaller error (better); `significant` = the 95 % bootstrap
interval of the change does not include 0.
