/*
 * node_main_template.ino - TEMPLATE of the node's hourly loop (ESP32 / Heltec LoRa board, Arduino core).
 *
 * The processing (quality check, humidity correction, calibration, message packing) is in node_processing.c and
 * is unit-tested. The four hardware functions marked HARDWARE below depend on the exact boards and libraries
 * the team installs (Sensirion SPS30 + SHT4x Arduino libraries, a LoRa/LoRaWAN library); fill them in with the
 * library examples. Everything else can be used as is.
 */
#include <Arduino.h>
#include <esp_sleep.h>
extern "C" {
#include "node_processing.h"
}

#define NODE_ID 1
RTC_DATA_ATTR float    pm_buf[MAX_READINGS];        /* survive deep sleep */
RTC_DATA_ATTR float    rh_buf[MAX_READINGS];
RTC_DATA_ATTR int      n_buf = 0;
RTC_DATA_ATTR uint32_t current_hour = 0;           /* hours since 2020-01-01 UTC (from the DS3231 RTC) */
RTC_DATA_ATTR uint8_t  interval_min = 5;           /* set by the gateway each hour (downlink) */
static const float CAL_COEF[3] = {1.0f, 0.0f, 0.0f};   /* replace with the co-location fit (a, b, c) */

/* ---- HARDWARE: fill in with the library examples ---------------------------------------------- */
float    read_sps30_pm25_after_60s(void) { /* power SPS30, wait 30 s, average 30 s, power off */ return NAN; }
float    read_sht45_rh(void)              { return NAN; }
float    read_battery_pct(void)           { return NAN; }   /* INA219 / ADC divider */
uint32_t rtc_hour_index(void)             { return 0; }     /* DS3231 UTC time -> hours since 2020-01-01 */
bool     lora_send(const uint8_t *msg, int len, uint8_t *downlink) { return false; }  /* fills downlink[0] */
/* ------------------------------------------------------------------------------------------------ */

void setup() {
    uint32_t hour = rtc_hour_index();
    if (hour != current_hour && n_buf > 0) {        /* a new hour started: close and send the last one */
        hour_summary_t s;
        uint8_t msg[PAYLOAD_BYTES], down[1] = {0};
        hourly_summary(pm_buf, rh_buf, n_buf, CAL_COEF, &s);
        encode_payload(NODE_ID, current_hour, &s, read_battery_pct(), msg);
        if (lora_send(msg, PAYLOAD_BYTES, down) && down[0] >= 1 && down[0] <= 15) interval_min = down[0];
        n_buf = 0;
    }
    current_hour = hour;
    if (n_buf < MAX_READINGS) {                     /* one reading this wake-up */
        pm_buf[n_buf] = read_sps30_pm25_after_60s();
        rh_buf[n_buf] = read_sht45_rh();
        n_buf++;
    }
    esp_sleep_enable_timer_wakeup((uint64_t)interval_min * 60ULL * 1000000ULL - 62ULL * 1000000ULL);
    esp_deep_sleep_start();
}

void loop() {}
