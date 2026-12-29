/* Driving from a phone through the kit's Bluetooth module (UART5, 9600 baud).
 * The app is in android/.  One command per line:
 *
 *   D<v>,<t>   drive: forward and left turn, -100..100 percent; repeated 10 times a second
 *   GO  STOP   start balancing, motors off
 *
 * and back, twice a second:  T<state>,<last stop>,<battery 0.1 V>,<tilt deg>,<position cm> */
#ifndef PHONE_H
#define PHONE_H

#include <stdbool.h>
#include <stdint.h>

typedef struct {
    bool ok;      /* a drive command within the last 0.5 s */
    float v, turn; /* m/s, rad/s */
    bool go, stop; /* arrived with this poll */
} phone_t;

/* Read what has arrived.  t counts control ticks. */
void phone_poll(phone_t *p, uint32_t t, uint32_t tick_hz);
void phone_report(int state, int stop, float vbat, float tilt_deg, float pos_m);

#endif
