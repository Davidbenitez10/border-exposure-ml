# Results summary

Every number below is read from `results/` by `pm25/report.py`. Event = PM2.5 ≥ 20 µg/m³ at the World Trade Bridge (research level, not a health standard). Test protocol: 5 time-ordered test blocks, training only on earlier hours. Counts are summed over the test blocks; *fold SD / var* = standard deviation / variance across the 5 blocks; [a–b] = 95 % block-bootstrap interval.

## 1. Sensor model (1 hour ahead), World Trade Bridge, 2025 test hours

| | Sensor model (21 inputs, with trucks) | Without trucks (19 inputs) | "Same as now" |
|---|---|---|---|
| TP (high hours caught) | 542 (fold SD 113, var 12,665) | 541 (fold SD 112, var 12,547) | 533 (fold SD 109, var 11,931) |
| FN (high hours missed) | 177 (fold SD 36, var 1,272) | 178 (fold SD 33, var 1,107) | 186 (fold SD 22, var 487) |
| FP (false alarms) | 270 (fold SD 37, var 1,366) | 250 (fold SD 33, var 1,070) | 186 (fold SD 22, var 464) |
| TN (quiet hours, no alert) | 5781 (fold SD 157, var 24,701) | 5801 (fold SD 155, var 24,052) | 5865 (fold SD 149, var 22,064) |
| Recall (TPR) | 75.4% [63.4%–83.8%] | 75.2% [63.2%–83.3%] | 74.1% [62.3%–81.3%] |
| Precision | 66.7% [55.6%–74.2%] | 68.4% [56.8%–75.7%] | 74.1% [61.7%–81.3%] |
| False-alarm rate (FPR) | 4.5% [3.1%–6.3%] | 4.1% [2.9%–5.8%] | 3.1% [2.3%–4.2%] |
| F1 | 0.708 [0.604–0.778] | 0.717 [0.609–0.787] | 0.741 [0.620–0.814] |
| Early warnings caught (clean now, high next) | 37% | 33% | 0% |
| Forecast error RMSE (µg/m³) | 3.62 [3.31–3.75] | 3.62 [3.31–3.76] | 4.03 [3.73–4.18] |
| R² | 0.76 [0.68–0.82] | 0.76 [0.68–0.82] | 0.71 [0.59–0.78] |

![](results/figures/03_confusion_matrix_sensor_model_1h.png)
![](results/figures/04_sensor_model_confusion_by_fold_variance.png)

Paired differences (95 % bootstrap):

| model        | minus                  | metric               |   difference |   ci95_low |   ci95_high | significant   |
|:-------------|:-----------------------|:---------------------|-------------:|-----------:|------------:|:--------------|
| sensor_model | persistence            | RMSE                 |      -0.404  |    -0.4972 |     -0.353  | True          |
| sensor_model | persistence            | F1                   |      -0.0333 |    -0.0623 |     -0.005  | True          |
| sensor_model | persistence            | recall_TPR           |       0.0125 |    -0.0551 |      0.0786 | False         |
| sensor_model | persistence            | false_alarm_rate_FPR |       0.0139 |     0.0036 |      0.0259 | True          |
| sensor_model | persistence            | AP                   |       0.0212 |     0.0081 |      0.0449 | True          |
| sensor_model | sensor_model_no_trucks | RMSE                 |      -0.0014 |    -0.0057 |      0.0061 | False         |
| sensor_model | sensor_model_no_trucks | F1                   |      -0.0085 |    -0.0179 |      0.0013 | False         |
| sensor_model | sensor_model_no_trucks | recall_TPR           |       0.0014 |    -0.016  |      0.0217 | False         |
| sensor_model | sensor_model_no_trucks | false_alarm_rate_FPR |       0.0033 |     0.0007 |      0.0063 | True          |
| sensor_model | sensor_model_no_trucks | AP                   |       0.0002 |    -0.0014 |      0.0016 | False         |

## 2. Early-warning model (3-24 hours ahead), World Trade Bridge, 2025 test hours

| Ahead | TP | FN | FP | TN | Recall ± fold SD | Precision | False-alarm rate | F1 | RMSE: early-warning / same as now | R²: early-warning / same as now |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 h | 426 | 289 | 217 | 5808 | 59.6% ± 29.5% | 66.3% | 3.6% | 0.627 | 4.52 / 5.47 | 0.63 / 0.46 |
| 6 h | 276 | 435 | 86 | 5923 | 38.8% ± 27.8% | 76.2% | 1.4% | 0.514 | 5.07 / 6.71 | 0.54 / 0.19 |
| 12 h | 222 | 489 | 49 | 5930 | 31.2% ± 20.7% | 81.9% | 0.8% | 0.452 | 5.47 / 7.81 | 0.46 / -0.10 |
| 24 h | 277 | 437 | 141 | 5775 | 38.8% ± 21.8% | 66.3% | 2.4% | 0.489 | 5.68 / 7.50 | 0.42 / -0.01 |

![](results/figures/06_confusion_matrix_early_warning_model.png)
![](results/figures/05_alert_quality_both_models_with_variance.png)

## 3. Three border crossings (1 hour ahead), with and without trucks

| Crossing | Model | TP | FN | FP | TN | Recall | False-alarm rate | F1 | RMSE (fold SD) |
|---|---|---|---|---|---|---|---|---|---|
| World Trade Bridge (Laredo, TX) | sensor model | 542 | 177 | 270 | 5781 | 75.4% | 4.5% | 0.708 | 3.62 (0.48) |
| World Trade Bridge (Laredo, TX) | sensor model no trucks | 541 | 178 | 250 | 5801 | 75.2% | 4.1% | 0.717 | 3.62 (0.49) |
| World Trade Bridge (Laredo, TX) | persistence | 533 | 186 | 186 | 5865 | 74.1% | 3.1% | 0.741 | 4.03 (0.41) |
| Peace Bridge (Buffalo, NY) | model with trucks | 612 | 84 | 422 | 4227 | 87.9% | 9.1% | 0.708 | 3.07 (0.73) |
| Peace Bridge (Buffalo, NY) | model no trucks | 605 | 91 | 400 | 4249 | 86.9% | 8.6% | 0.711 | 3.07 (0.73) |
| Peace Bridge (Buffalo, NY) | persistence | 522 | 174 | 173 | 4476 | 75.0% | 3.7% | 0.750 | 3.43 (1.08) |
| Pacific Highway (Blaine, WA) | model with trucks | 580 | 239 | 673 | 5553 | 70.8% | 10.8% | 0.560 | 2.37 (0.37) |
| Pacific Highway (Blaine, WA) | model no trucks | 581 | 238 | 688 | 5538 | 70.9% | 11.1% | 0.556 | 2.37 (0.37) |
| Pacific Highway (Blaine, WA) | persistence | 476 | 343 | 343 | 5883 | 58.1% | 5.5% | 0.581 | 2.59 (0.32) |

Event levels: World Trade Bridge 20, Peace Bridge 15, Pacific Highway 10 µg/m³ (each site's high hours). Trucks: CBP average wait (WTB), real hourly truck counts (Peace Bridge, Pacific Highway + measured wait).

![](results/figures/07_three_bridges_with_without_trucks.png)

## 4. Forward test on fall 2026 (frozen models, data never seen)

| Ahead | Model | TP | FN | FP | TN | Recall | Precision | False-alarm rate | RMSE |
|---|---|---|---|---|---|---|---|---|---|
| 1 h ahead | sensor model | 69 | 14 | 33 | 1462 | 83.1% | 67.7% | 2.2% | 3.34 |
| 1 h ahead | persistence | 57 | 26 | 26 | 1469 | 68.7% | 68.7% | 1.7% | 3.98 |
| 3 h ahead | early warning model | 50 | 33 | 21 | 1464 | 60.2% | 70.4% | 1.4% | 3.55 |
| 3 h ahead | persistence | 52 | 31 | 31 | 1454 | 62.6% | 62.6% | 2.1% | 4.42 |
| 6 h ahead | early warning model | 35 | 47 | 2 | 1478 | 42.7% | 94.6% | 0.1% | 3.87 |
| 6 h ahead | persistence | 43 | 39 | 40 | 1440 | 52.4% | 51.8% | 2.7% | 4.91 |
| 12 h ahead | early warning model | 30 | 52 | 5 | 1469 | 36.6% | 85.7% | 0.3% | 4.40 |
| 12 h ahead | persistence | 35 | 47 | 49 | 1425 | 42.7% | 41.7% | 3.3% | 5.60 |
| 24 h ahead | early warning model | 32 | 45 | 5 | 1464 | 41.6% | 86.5% | 0.3% | 4.29 |
| 24 h ahead | persistence | 23 | 54 | 60 | 1409 | 29.9% | 27.7% | 4.1% | 6.17 |

![](results/figures/16_forward_test_2026_timeline.png)

## 5. RQ1: does traffic improve the forecast?

Across 25 comparisons (5 input sets × 5 horizons) the truck inputs changed the forecast error by at most 0.043 µg/m³ (0.7 %); 5 small gains were statistically detectable and 0 made it worse.

The clock alone explains 86% at Peace Bridge (Buffalo, NY) and 87% at Pacific Highway (Blaine, WA) of the hourly truck counts, so the time inputs already carry the truck schedule.

But trucks DO raise the bridge's own pollution. At the Peace Bridge, the local layer (near-road monitor minus background monitor, 8,626 hours) is +0.92 [0.65–1.17] µg/m³ higher on weekdays, rises +0.75 [0.54–0.97] µg/m³ per 100 trucks/hour (hour-of-day controlled), and is +0.52 [0.31–0.76] µg/m³ higher when the wind blows from the customs plaza. The effect is real but small next to the regional swings, which is why a regional monitor's forecast does not need it - and why sensors upwind and downwind of the truck queue are the right next test.

**How many µg/m³ do idling trucks add?** Physics input: idling trucks = arrival rate × wait (Little's law), divided by wind speed (dilution) and weighted by how directly the wind blows from the customs plaza. At the Peace Bridge each unit of this idling load adds 2.50 [1.64–3.47] µg/m³ to the local layer (clock-controlled); e.g. 250 trucks/h with a 3 m/s wind straight from the plaza ≈ 2.1 µg/m³. Idling trucks are 2.7 % of the near-road PM2.5 on average, 5.4 % on busy weekday hours with wind from the plaza and 11 % when that wind is also light.

As a forecast input it still adds no detectable skill at either crossing (largest change 0.50 %, none significant), even at Pacific Highway where measured waits give the real number of idling trucks: it explains how much trucks add, not when the regional air will change.

![](results/figures/09_rq1_traffic_with_without_trucks.png)
![](results/figures/18_trucks_follow_the_clock.png)
![](results/figures/19_rq1_trucks_local_layer_peace_bridge.png)
![](results/figures/20_rq1_idling_trucks_physics_peace_bridge.png)

## 6. How far ahead can it forecast?

|   hours ahead (R²) |   Pacific Highway (Blaine, WA) |   Peace Bridge (Buffalo, NY) |   World Trade Bridge (Laredo, TX) |
|-------------------:|-------------------------------:|-----------------------------:|----------------------------------:|
|                  1 |                           0.57 |                         0.73 |                              0.76 |
|                  2 |                           0.41 |                         0.59 |                              0.67 |
|                  3 |                           0.36 |                         0.5  |                              0.59 |
|                  6 |                           0.27 |                         0.35 |                              0.44 |
|                  9 |                           0.22 |                         0.27 |                              0.35 |
|                 12 |                           0.2  |                         0.2  |                              0.27 |
|                 18 |                           0.16 |                         0.12 |                              0.18 |
|                 24 |                           0.14 |                         0.07 |                              0.14 |

![](results/figures/08_forecast_horizons_three_bridges.png)

## 7. Which extra data improve the forecast

% change in forecast error (negative = better):

| model                                  |     1 |     6 |     12 |
|:---------------------------------------|------:|------:|-------:|
| + air pressure                         | -0.44 | -1.35 |  -2.05 |
| + mixing height                        |  0.07 | -0.59 |  -2.02 |
| + rain                                 | -0.08 | -0.39 |   0.1  |
| + satellite smoke (yesterday's map)    |  0.02 | -0.17 |   1.56 |
| + weather forecast (issued day before) | -0.34 | -3.22 |  -6.16 |
| + weather forecast (short-range)       | -0.43 | -5.51 | -10.94 |

![](results/figures/10_extra_data_sources_gain.png)

### Upwind monitors and air-quality forecast

% change in forecast error (negative = better):

| model                       |     1 |     6 |     12 |
|:----------------------------|------:|------:|-------:|
| + CAMS air-quality forecast | -0.47 | -5.08 |  -9.79 |
| + Corpus Christi coast      | -0.88 | -2.33 |  -3.46 |
| + Eagle Pass                |  0.08 | -0.54 |  -0.76 |
| + Rio Grande Valley         | -1.09 | -6.18 |  -7.15 |
| + San Antonio               | -0.69 | -0.71 |  -0.45 |
| + all 4 upwind regions      | -1.36 | -5.61 |  -6.67 |
| + upwind + CAMS             | -1.53 | -8.4  | -11.76 |

### Perfect weather forecast (upper bound)

% change in forecast error (negative = better):

| model            |     1 |     3 |     6 |    12 |
|:-----------------|------:|------:|------:|------:|
| perfect forecast | -0.43 | -2.56 | -3.53 | -6.92 |

### Which weather brings high PM2.5

Wind from the south-east: 14 % of hours ≥ 20 µg/m³; from the north: 5 % (farm-burning smoke from Mexico and Central America arrives on south-east winds in spring).

![](results/figures/11_high_pm25_by_wind_direction.png)

## 8. Model choice

| model       |   RMSE |    R2 |   change_pct |   ci95_low |   ci95_high | significant   |
|:------------|-------:|------:|-------------:|-----------:|------------:|:--------------|
| SVM (C=1)   |  3.907 | 0.723 |        7.826 |      0.038 |       0.393 | True          |
| SVM (C=10)  |  3.885 | 0.726 |        7.22  |      0.088 |       0.437 | True          |
| persistence |  4.028 | 0.706 |       11.15  |      0.355 |       0.504 | True          |

(change vs Random Forest + Gradient Boosting; positive = worse)

## 9. RQ2: does adaptive sampling save energy? (decision making)

2025 test period, careful firmware, realistic solar:

| policy              |   energy_Wh_per_day |   energy_saved_vs_1min_pct |   pct_high_hours_sampled_fast |   pct_onset_hours_sampled_fast |   battery_min_pct |   dead_hours |
|:--------------------|--------------------:|---------------------------:|------------------------------:|-------------------------------:|------------------:|-------------:|
| fixed 1 min         |                7.75 |                       0    |                        100    |                         100    |             43.47 |            0 |
| fixed 2 min         |                3.9  |                      49.72 |                        100    |                         100    |             75.4  |            0 |
| fixed 5 min         |                1.58 |                      79.54 |                          0    |                           0    |             78.17 |            0 |
| fixed 10 min        |                0.82 |                      89.49 |                          0    |                           0    |             79.06 |            0 |
| fixed 15 min        |                0.56 |                      92.8  |                          0    |                           0    |             79.35 |            0 |
| adaptive            |                1.38 |                      82.19 |                         56.47 |                           0    |             79.17 |            0 |
| adaptive+alert      |                1.87 |                      75.88 |                         75.38 |                          37.1  |             79.17 |            0 |
| final               |                2.16 |                      72.07 |                         87.76 |                          52.69 |             79.17 |            0 |
| final+fallback      |                2.7  |                      65.14 |                         87.76 |                          52.69 |             79.17 |            0 |
| final-no-escalation |                2.06 |                      73.39 |                         83.31 |                          48.39 |             79.17 |            0 |
| final-no-hysteresis |                2    |                      74.21 |                         83.73 |                          37.1  |             79.17 |            0 |

Fall 2026 (frozen model):

| policy              |   energy_Wh_per_day |   energy_saved_vs_1min_pct |   pct_high_hours_sampled_fast |   pct_onset_hours_sampled_fast |   battery_min_pct |   dead_hours |
|:--------------------|--------------------:|---------------------------:|------------------------------:|-------------------------------:|------------------:|-------------:|
| fixed 1 min         |                7.75 |                       0    |                        100    |                         100    |             64.94 |            0 |
| fixed 2 min         |                3.9  |                      49.72 |                        100    |                         100    |             72.58 |            0 |
| fixed 5 min         |                1.58 |                      79.54 |                          0    |                           0    |             77.12 |            0 |
| fixed 10 min        |                0.82 |                      89.49 |                          0    |                           0    |             78.52 |            0 |
| fixed 15 min        |                0.56 |                      92.8  |                          0    |                           0    |             78.98 |            0 |
| adaptive            |                1.26 |                      83.79 |                         57.83 |                           0    |             78.41 |            0 |
| adaptive+alert      |                1.54 |                      80.08 |                         83.13 |                          46.15 |             77.26 |            0 |
| final               |                1.69 |                      78.19 |                         86.75 |                          57.69 |             71.71 |            0 |
| final+fallback      |                1.76 |                      77.24 |                         86.75 |                          57.69 |             71.71 |            0 |
| final-no-escalation |                1.63 |                      78.98 |                         86.75 |                          57.69 |             73.89 |            0 |
| final-no-hysteresis |                1.58 |                      79.62 |                         83.13 |                          46.15 |             75.19 |            0 |

![](results/figures/14_rq2_energy_by_sampling_policy.png)
![](results/figures/12_probability_reliability.png)
![](results/figures/13_controller_decision_surface.png)

## 10. Digital twin (3 nodes + gateway, fall 2026)

| node                                  |   hours |   messages_received_pct |   dead_hours |   energy_Wh_per_day |   battery_min_pct |   battery_end_pct |   samples_per_day |   sensor_error_raw_rmse |   sensor_error_calibrated_rmse |   forecast_rmse |   high_hours |   TP |   FN |   FP |   TN |   mean_interval_high_hours |   mean_interval_clean_hours |
|:--------------------------------------|--------:|------------------------:|-------------:|--------------------:|------------------:|------------------:|------------------:|------------------------:|-------------------------------:|----------------:|-------------:|-----:|-----:|-----:|-----:|---------------------------:|----------------------------:|
| Node 1 - beside CAMS 313 (co-located) |    1082 |                   97.6  |            0 |                1.34 |             90.36 |             99.17 |            238.31 |                    9.1  |                           0.9  |            2.87 |           22 |   18 |    4 |   10 | 1009 |                       2.6  |                        8.42 |
| Node 2 - truck queue                  |    1082 |                   96.86 |            0 |                1.53 |             85.71 |             99.17 |            274.27 |                    9.37 |                           1.01 |            3.31 |           28 |   23 |    5 |   23 |  982 |                       2.03 |                        8.22 |
| Node 3 - partly shaded                |    1082 |                   97.41 |            0 |                1.27 |             88.68 |             99.02 |            226.45 |                    8.71 |                           0.79 |            2.66 |           14 |    9 |    5 |   11 | 1015 |                       3.46 |                        8.44 |

![](results/figures/15_digital_twin_nodes.png)

