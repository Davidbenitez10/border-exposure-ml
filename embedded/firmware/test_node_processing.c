/* Unit test: C node processing == Python reference.
 *   gcc -std=c99 -Wall -O2 test_node_processing.c node_processing.c -lm -o test_node && ./test_node   */
#include <math.h>
#include <stdio.h>
#include "node_processing.h"
#include "test_vectors.h"

static int fails = 0;
static void check_f(const char *what, int c, float got, float exp) {
    int ok = (isnan(exp) && isnan(got)) || fabsf(got - exp) < 1e-3f;
    if (!ok) { printf("FAIL case %d %s: got %f expected %f\n", c, what, got, exp); fails++; }
}
static void check_u(const char *what, int c, unsigned got, unsigned exp) {
    if (got != exp) { printf("FAIL case %d %s: got %u expected %u\n", c, what, got, exp); fails++; }
}

#define RUN(i)                                                                              \
    do {                                                                                    \
        int n = (int)(sizeof(PM##i) / sizeof(float)), k;                                    \
        uint8_t valid[MAX_READINGS], msg[PAYLOAD_BYTES];                                    \
        hour_summary_t s;                                                                   \
        check_u("flags(qc)", i, qc_readings(PM##i, n, valid) | (EXP_FLAGS##i & FLAG_COMPLETE), EXP_FLAGS##i); \
        for (k = 0; k < n; k++) check_u("valid", i, valid[k], VALID##i[k]);                 \
        hourly_summary(PM##i, RH##i, n, COEF, &s);                                          \
        check_f("pm25_raw", i, s.pm25_raw, EXP_RAW##i);                                     \
        check_f("pm25_calibrated", i, s.pm25_calibrated, EXP_CAL##i);                       \
        check_u("flags", i, s.flags, EXP_FLAGS##i);                                         \
        check_u("n_valid", i, s.n_valid, EXP_NVALID##i);                                    \
        encode_payload(NODE##i, HOUR##i, &s, BATT##i, msg);                                 \
        for (k = 0; k < PAYLOAD_BYTES; k++) check_u("payload byte", i, msg[k], EXP_MSG##i[k]); \
    } while (0)

int main(void) {
    RUN(0); RUN(1); RUN(2); RUN(3);
    if (fails) { printf("%d check(s) failed\n", fails); return 1; }
    printf("all %d embedded-processing cases match the Python reference\n", N_CASES);
    return 0;
}
