#include "phone.h"

#include <string.h>

#include "board.h"

#define V_MAX 0.5f /* m/s at 100 percent */
#define TURN_MAX 1.5f /* rad/s */

/* A number from -100 to 100 that ends at `end`; moves past it. */
static bool percent(const char **s, char end, float *v)
{
    const char *p = *s;
    bool neg = *p == '-';
    int n = 0, digits = 0;
    if (neg) p++;
    for (; *p >= '0' && *p <= '9' && digits < 4; p++, digits++) n = 10 * n + (*p - '0');
    if (!digits || n > 100 || *p != end) return false;
    *s = p + 1;
    *v = (float)(neg ? -n : n) * 0.01f;
    return true;
}

static void line(phone_t *p, const char *s, uint32_t t, uint32_t *last)
{
    float v, turn;
    if (!strcmp(s, "STOP")) {
        p->stop = true;
    } else if (!strcmp(s, "GO")) {
        p->go = true;
    } else if (*s++ == 'D' && percent(&s, ',', &v) && percent(&s, 0, &turn)) {
        p->v = v * V_MAX;
        p->turn = turn * TURN_MAX;
        p->ok = true;
        *last = t;
    }
}

void phone_poll(phone_t *p, uint32_t t, uint32_t tick_hz)
{
    static char buf[24];
    static unsigned n; /* sizeof buf = the line is too long, skip it */
    static uint32_t last;
    int c;
    p->go = p->stop = false;
    while ((c = phone_getc()) >= 0) {
        if (c == '\n' || c == '\r') {
            if (n && n < sizeof buf) {
                buf[n] = 0;
                line(p, buf, t, &last);
            }
            n = 0;
        } else if (n < sizeof buf - 1) {
            buf[n++] = (char)c;
        } else {
            n = sizeof buf;
        }
    }
    if (p->ok && t - last > tick_hz / 2) p->ok = false;
    if (!p->ok) p->v = p->turn = 0;
}

static char *integer(char *s, float x)
{
    int n = (int)(x < 0 ? x - 0.5f : x + 0.5f);
    char b[6];
    unsigned k = 0;
    if (n < 0) {
        *s++ = '-';
        n = -n;
    }
    if (n > 99999) n = 99999;
    do b[k++] = (char)('0' + n % 10); while (n /= 10);
    while (k) *s++ = b[--k];
    return s;
}

void phone_report(int state, int stop, float vbat, float tilt_deg, float pos_m)
{
    const float v[5] = {(float)state, (float)stop, vbat * 10, tilt_deg, pos_m * 100};
    char b[48], *s = b;
    *s++ = 'T';
    for (int i = 0; i < 5; i++) {
        s = integer(s, v[i]);
        *s++ = i < 4 ? ',' : '\n';
    }
    phone_write(b, (unsigned)(s - b));
}
