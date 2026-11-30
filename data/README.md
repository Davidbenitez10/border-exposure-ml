# Data

Every file is hourly unless noted. **Timestamps are UTC and label the START of the hour**; a `timestamp_local`
column (US Central for Laredo) is included for reading. Empty cells mean "not measured": never zero.

## `world_trade_bridge/` (Laredo, TX: the project site)
| File | Contents | Source |
|---|---|---|
| `hourly_2024.csv`, `hourly_2025.csv` | `pm25` (µg/m³) at TCEQ CAMS 313 (EPA 48-479-0313), airport weather: `temperature_c`, `dew_point_c`, `relative_humidity`, `wind_speed_ms`, `wind_direction_deg` (direction the wind comes FROM) | TCEQ / EPA; Laredo airport KLRD via Iowa Environmental Mesonet |
| `hourly_2026.csv` | Same, 1 Sep - 6 Nov 2026 (forward test, digital twin, dashboard) | same |
| `clouds_2025.csv`, `clouds_2026.csv` | `cloud_octas`, `clear_sky_fraction` (Kasten-Czeplak) for solar charging. 2025 misses 37 hours (filled from the nearest hour) | KLRD cloud reports |
| `cbp_wait_average_2025.csv` | CBP's published AVERAGE commercial wait for each month × weekday × hour (`wait_lookup_min`), `bridge_open`, `holiday` | U.S. CBP Border Wait Times |
| `cbp_wait_live_2026.csv` | The REAL commercial wait CBP posted each hour (`wait_std_min`, `lanes_open_std`), 15 Sep - 6 Nov 2026 (posted in 24 % of hours) | CBP live feed, saved hourly by the team |

## `upwind_monitors/` (South Texas, 2024-2025)
| File | Contents |
|---|---|
| `south_texas_pm25_hourly.csv` | Hourly PM2.5 at 14 EPA/TCEQ monitors: `site_id`, `timestamp_utc`, `pm25`, `instruments` (2 = two collocated instruments averaged), `parameter` (EPA code 88101 regulatory or 88502 continuous). One row per site and hour, sorted by site and time |
| `south_texas_pm25_sites.csv` | Site id, county, **region**, latitude, longitude, **distance (km) and direction (degrees) from the World Trade Bridge**, hours of data. The early-warning model takes its regions from this file |

Regions: **Rio Grande Valley** (McAllen/Edinburg, Brownsville; SE, 196-291 km), **Corpus Christi coast** (E, 205-221 km),
**Eagle Pass** (NW, 152 km), **San Antonio** (N, 197-251 km). Source: EPA AirData (`hourly_88101`, `hourly_88502`);
2026 is not published yet. Values are kept as EPA reported them (5,572 hours slightly negative, the instruments' noise;
the tree models only use thresholds, so this does not change the forecast). New Year's fireworks show up as single hours
up to 981 µg/m³ in San Antonio (real, not an error).

## `forecasts/` (for the World Trade Bridge location, 27.60 N, 99.55 W; 2024 - 12 Nov 2026)
| File | Contents | Source |
|---|---|---|
| `weather_forecast_day_ahead.csv` | Weather forecast issued the DAY BEFORE for each hour: temperature, humidity, dew point, rain, pressure, wind, clouds | Open-Meteo previous-runs API |
| `weather_forecast_short_range.csv` | Latest short-range forecast (best case) + mixing height (`boundary_layer_height`) | Open-Meteo historical forecast API |
| `air_quality_forecast_cams.csv` | `pm2_5`, `pm10`, `dust`, `carbon_monoxide` (smoke tracer), `aerosol_optical_depth` | Copernicus CAMS via Open-Meteo |
| `satellite_smoke_hms_laredo.csv` | One row per day: `smoke_over_laredo` (0/1), `max_density` (0 none, 1 light, 2 medium, 3 heavy), number of smoke polygons over Laredo | NOAA Hazard Mapping System |

The three forecast files cover 2024-2025 and 25 Aug - 12 Nov 2026 (the months the models and the 2026 test need), so
January-August 2026 is intentionally absent.

## Other border crossings (the method on two more crossings, and RQ1 with REAL truck counts)
| Folder | PM2.5 + weather | Trucks |
|---|---|---|
| `peace_bridge/` (Buffalo, NY; 2014-2015) | `hourly_2014/2015.csv` near-road monitor (Busti Ave) + airport weather; `background/hourly_2014/2015.csv` = PM2.5 at the background monitor (PS 198), used for the local-layer test. The near-road study ran Aug 2014 - Sep 2015, so 2014 has PM2.5 in 38 % of hours; `black_carbon_busti_hourly.csv` = black carbon (`bc_busti`, 880 nm, µg/m³) and UV absorption (`uv370_busti`) at the near-road monitor, 7 Aug - 31 Dec 2014 (3,473 hours, NYSDEC Division of Air Resources, shared with the team; local standard time converted to UTC), used by the black-carbon test | `truck_counts_hourly.csv`: real hourly counts both directions (Aug 2014 - Sep 2015) |
| `pacific_highway/` (Blaine, WA; 2024-2025) | `hourly_2024/2025.csv` | `truck_counts_hourly.csv`: real hourly counts + measured wait (`wait_to_us_min`) |

## `sources/`
`PVWatts_World_Trade_Bridge.pdf`: monthly solar energy for the node's panel (NREL PVWatts).

## Data check
`results/01_data_acquisition/data_audit.csv` (stage 1) lists for every file: rows, time span, duplicate rows, missing hours,
values outside physical ranges and negative PM2.5. Current status: no duplicates, no out-of-range values; missing hours only
where described above. PM2.5 coverage at the World Trade Bridge: 94 % (2024), 93 % (2025), 99 % (2026).

## Rules used everywhere
- Negative PM2.5 values are instrument noise and are set to 0 before modelling.
- An input may only use data known at the END of hour t (the forecast for t+h is issued then).
- A traffic value that was not posted stays empty; a flag says whether a value exists.
- Re-download with the functions in `pm25/data_acquisition.py` (`download_*`, `fetch_cbp_now`).
