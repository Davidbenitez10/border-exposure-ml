/*
 * node_processing.h - on-node PM2.5 processing for the World Trade Bridge solar sensor node.
 *
 * Portable C99, no hardware libraries: the same math as pm25/embedded_processing.py (the reference),
 * checked by test_node_processing.c against numbers produced by the Python module.
 * Drop node_processing.c/.h into the ESP32 (Arduino or ESP-IDF) or STM32 project and call:
 *
 *   1. qc_readings()        quality-check the hour's SPS30 readings (range, stuck sensor, spike)
 *   2. hourly_summary()     mean of the valid readings + humidity correction + calibration
 *   3. encode_payload()     13-byte LoRa uplink message
 *   4. (downlink)           1 byte from the gateway = minutes until the next reading (1..15)
 */
#ifndef NODE_PROCESSING_H
#define NODE_PROCESSING_H

#include <stdint.h>

#define PM_MIN          0.0f      /* SPS30 range, ug/m3 */
#define PM_MAX          1000.0f
#define STUCK_N         5         /* same value this many times in a row = stuck */
#define SPIKE_FACTOR    5.0f      /* spike: > 5 x median AND > median + 50 */
#define SPIKE_ABS       50.0f
#define MIN_VALID       3         /* valid readings for a complete hour */
#define KAPPA           0.25f     /* humidity growth of the particles (kappa-Koehler) */
#define MAX_READINGS    64        /* at most one reading per minute */
#define PAYLOAD_BYTES   13

#define FLAG_COMPLETE   0x01
#define FLAG_STUCK      0x02
#define FLAG_RANGE      0x04
#define FLAG_SPIKE      0x08

typedef struct {
    float   pm25_raw;          /* mean of valid readings (NAN if none) */
    float   pm25_calibrated;   /* a * PM_dry + b * RH + c, >= 0       */
    float   rh;                /* mean humidity, %                    */
    uint8_t n_valid;
    uint8_t n_total;
    uint8_t flags;
} hour_summary_t;

uint8_t qc_readings(const float *pm, int n, uint8_t *valid);
float   humidity_growth_correction(float pm, float rh);
float   calibrate(float pm_raw, float rh, const float coef[3]);
void    hourly_summary(const float *pm, const float *rh, int n, const float coef[3], hour_summary_t *out);
int     encode_payload(uint8_t node_id, uint32_t hour_index, const hour_summary_t *s, float battery_pct,
                       uint8_t out[PAYLOAD_BYTES]);

#endif
