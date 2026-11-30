# Embedded processing (sensor node)

| File | What it is | Status |
|---|---|---|
| `firmware/node_processing.c/.h` | Quality check, humidity correction, calibration, hourly average, 13-byte LoRa message. Portable C99. | **Unit-tested** against the Python reference |
| `firmware/test_node_processing.c` + `test_vectors.h` | Test: the C code gives the same numbers as `pm25/embedded_processing.py` | Passes |
| `firmware/node_main_template.ino` | Hourly loop for the ESP32 node (wake, read, sleep, send once an hour, receive the next interval) | Template: four hardware functions to fill in with the sensor/radio library examples |
| `make_test_vectors.py` | Regenerates `test_vectors.h` from the Python module | |

Run the test (any computer with gcc):
```
cd embedded/firmware
gcc -std=c99 -Wall -O2 test_node_processing.c node_processing.c -lm -o test_node && ./test_node
```

## What the node does every hour
1. Wakes every *interval* minutes (1-15, chosen by the gateway's controller), runs the SPS30 for 60 s, keeps one PM2.5 and one humidity reading.
2. **Quality check**: out of range (< 0 or > 1000 µg/m³), stuck sensor (same value 5 times), isolated spike (> 5× the hour's median and > median + 50).
3. **Hourly mean** of the valid readings; the hour is *complete* with ≥ 3 valid readings.
4. **Humidity correction + calibration**: `PM_dry = PM_raw / (1 + 0.25·f/(1−f))`, `PM_cal = a·PM_dry + b·RH + c` (a, b, c from 2-3 weeks beside CAMS 313).
5. **LoRa message** (13 bytes, little-endian): node id (1), hour index since 2020-01-01 UTC (4), raw PM2.5 ×10 (2), calibrated PM2.5 ×10 (2), RH % (1), battery % (1), valid readings (1), flags (1: complete, stuck, range, spike).
6. **Downlink** (1 byte): minutes until the next reading.
