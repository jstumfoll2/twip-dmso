#include "pad.h"

#include <math.h>

#include "board.h"

#define LEN 9
#define LOST 10 /* readings, 0.2 s */

#define V_SLOW 0.25f /* m/s */
#define V_FAST 0.5f
#define TURN 1.5f /* rad/s */

static const uint8_t READ[LEN] = {0x01, 0x42};
/* Enter configuration, turn the sticks on and lock that mode, leave configuration. */
static const uint8_t SETUP[3][LEN] = {
    {0x01, 0x43, 0, 1},
    {0x01, 0x44, 0, 1, 0x03},
    {0x01, 0x43, 0, 0, 0x5A, 0x5A, 0x5A, 0x5A, 0x5A},
};

void pad_poll(pad_t *p)
{
    static unsigned bad = LOST, step;
    uint8_t r[LEN];

    p->pressed = 0;
    /* While there is no stick data, every 16th to 18th exchange is the setup sequence. */
    if (bad >= LOST && step >= 15) {
        pad_transfer(SETUP[step - 15], r, LEN);
        step = step == 17 ? 0 : step + 1;
        return;
    }
    step++;
    pad_transfer(READ, r, LEN);
    p->id = r[1];
    if ((r[1] >> 4) != 7 || r[2] != 0x5A) {
        p->bad++;
        if (bad < LOST && ++bad == LOST) {
            p->ok = false;
            p->buttons = 0;
            step = 0;
        }
        return;
    }
    uint16_t b = (uint16_t)~(r[3] | r[4] << 8);
    if (p->ok) /* a button already down when the controller appears does not count */
        p->pressed = b & (uint16_t)~p->buttons;
    p->buttons = b;
    p->rx = r[5];
    p->ry = r[6];
    p->lx = r[7];
    p->ly = r[8];
    p->ok = true;
    p->good++;
    bad = step = 0;
}

/* -1..1 with a dead band around the center. */
static float axis(uint8_t raw)
{
    float x = ((float)raw - 128.0f) / 127.0f, a = fabsf(x);
    if (a < 0.15f) return 0;
    a = (a - 0.15f) / 0.85f;
    if (a > 1) a = 1;
    return x < 0 ? -a : a;
}

void pad_drive(const pad_t *p, float *v, float *turn)
{
    *v = *turn = 0;
    if (!p->ok) return;
    float fwd = -axis(p->ly), left = -axis(p->rx);
    if (p->buttons & PAD_UP) fwd = 1;
    if (p->buttons & PAD_DOWN) fwd = -1;
    if (p->buttons & PAD_LEFT) left = 1;
    if (p->buttons & PAD_RIGHT) left = -1;
    *v = fwd * (p->buttons & PAD_R1 ? V_FAST : V_SLOW);
    *turn = left * TURN;
}
