/* node_processing.c - see node_processing.h. Same math as pm25/embedded_processing.py. */
#include "node_processing.h"
#include <math.h>
#include <string.h>

static float median_of(const float *x, int n) {
    float a[MAX_READINGS];
    int i, j;
    for (i = 0; i < n; i++) {                 /* insertion sort, n <= 64 */
        float v = x[i];
        for (j = i - 1; j >= 0 && a[j] > v; j--) a[j + 1] = a[j];
        a[j + 1] = v;
    }
    return (n % 2) ? a[n / 2] : 0.5f * (a[n / 2 - 1] + a[n / 2]);
}

uint8_t qc_readings(const float *pm, int n, uint8_t *valid) {
    uint8_t flags = 0;
    int i, k, run = 1, nv = 0;
    float good[MAX_READINGS];
    if (n > MAX_READINGS) n = MAX_READINGS;
    for (i = 0; i < n; i++) {
        int finite = !isnan(pm[i]) && !isinf(pm[i]);
        valid[i] = finite && pm[i] >= PM_MIN && pm[i] <= PM_MAX;
        if (finite && !valid[i]) flags |= FLAG_RANGE;
    }
    for (i = 1; i < n; i++) {                 /* stuck sensor */
        run = (pm[i] == pm[i - 1]) ? run + 1 : 1;
        if (run >= STUCK_N) {
            flags |= FLAG_STUCK;
            for (k = i - STUCK_N + 1; k <= i; k++) valid[k] = 0;
        }
    }
    for (i = 0; i < n; i++) if (valid[i]) good[nv++] = pm[i];
    if (nv >= 3) {                            /* isolated spikes */
        float med = median_of(good, nv);
        float base = med > 1.0f ? med : 1.0f;
        for (i = 0; i < n; i++) {
            if (valid[i] && pm[i] > SPIKE_FACTOR * base && pm[i] > med + SPIKE_ABS) {
                valid[i] = 0;
                flags |= FLAG_SPIKE;
            }
        }
    }
    return flags;
}

float humidity_growth_correction(float pm, float rh) {
    float f = rh < 0.0f ? 0.0f : (rh > 95.0f ? 95.0f : rh);
    f /= 100.0f;
    return pm / (1.0f + KAPPA * f / (1.0f - f));
}

float calibrate(float pm_raw, float rh, const float coef[3]) {
    float v = coef[0] * humidity_growth_correction(pm_raw, rh) + coef[1] * rh + coef[2];
    return v > 0.0f ? v : 0.0f;
}

void hourly_summary(const float *pm, const float *rh, int n, const float coef[3], hour_summary_t *out) {
    uint8_t valid[MAX_READINGS];
    double s = 0.0, srh = 0.0;
    int i, nv = 0, nrh = 0;
    if (n > MAX_READINGS) n = MAX_READINGS;
    out->flags = qc_readings(pm, n, valid);
    for (i = 0; i < n; i++) {
        if (valid[i]) { s += pm[i]; nv++; }
        if (!isnan(rh[i])) { srh += rh[i]; nrh++; }
    }
    out->n_valid = (uint8_t)nv;
    out->n_total = (uint8_t)n;
    out->rh = nrh ? (float)(srh / nrh) : NAN;
    if (nv >= MIN_VALID) out->flags |= FLAG_COMPLETE;
    if (nv) {
        out->pm25_raw = (float)(s / nv);
        out->pm25_calibrated = calibrate(out->pm25_raw, isnan(out->rh) ? 60.0f : out->rh, coef);
    } else {
        out->pm25_raw = NAN;
        out->pm25_calibrated = NAN;
    }
}

static uint16_t to_tenths(float v) {
    if (isnan(v) || isinf(v)) return 0xFFFF;
    if (v < 0.0f) v = 0.0f;
    if (v > 6553.4f) v = 6553.4f;
    return (uint16_t)lroundf(v * 10.0f);
}

int encode_payload(uint8_t node_id, uint32_t hour_index, const hour_summary_t *s, float battery_pct,
                   uint8_t out[PAYLOAD_BYTES]) {
    uint16_t raw = to_tenths(s->pm25_raw), cal = to_tenths(s->pm25_calibrated);
    float b = battery_pct < 0.0f ? 0.0f : (battery_pct > 100.0f ? 100.0f : battery_pct);
    out[0] = node_id;
    out[1] = (uint8_t)(hour_index & 0xFF);         /* little-endian, same as Python "<BIHHBBBB" */
    out[2] = (uint8_t)((hour_index >> 8) & 0xFF);
    out[3] = (uint8_t)((hour_index >> 16) & 0xFF);
    out[4] = (uint8_t)((hour_index >> 24) & 0xFF);
    out[5] = (uint8_t)(raw & 0xFF);  out[6] = (uint8_t)(raw >> 8);
    out[7] = (uint8_t)(cal & 0xFF);  out[8] = (uint8_t)(cal >> 8);
    out[9] = isnan(s->rh) ? 255 : (uint8_t)lroundf(s->rh < 0 ? 0 : (s->rh > 100 ? 100 : s->rh));
    out[10] = (uint8_t)lroundf(b);
    out[11] = s->n_valid;
    out[12] = s->flags;
    return PAYLOAD_BYTES;
}
