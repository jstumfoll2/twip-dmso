/* Flat C interface to the core for ctypes (src/twip/firmware.py). */
#include <stdlib.h>

#include "twip_core.h"

core_t *h_new(void)
{
    core_t *c = malloc(sizeof *c);
    core_init(c);
    return c;
}

void h_free(core_t *c) { free(c); }

static meas_t meas(const float *a, const int32_t *n)
{
    meas_t m = {a[0], a[1], n[0], n[1]};
    return m;
}

void h_idle(core_t *c, const float *a, const int32_t *n) { meas_t m = meas(a, n); core_idle(c, &m); }
void h_start(core_t *c, const float *a, const int32_t *n) { meas_t m = meas(a, n); core_start(c, &m); }

/* out: u, vl, vr, y[4], xhat[4], fhat[2], |W| */
void h_step(core_t *c, const float *a, const int32_t *n, float *out)
{
    meas_t m = meas(a, n);
    core_step(c, &m);
    *out++ = c->u;
    *out++ = c->vl;
    *out++ = c->vr;
    for (int i = 0; i < N; i++) *out++ = c->y[i];
    for (int i = 0; i < N; i++) *out++ = c->xhat[i];
    *out++ = c->fhat[0];
    *out++ = c->fhat[1];
    *out++ = core_wnorm(c);
}

int h_set(core_t *c, const char *name, float v) { return core_set(c, name, v); }
float h_get(const core_t *c, const char *name) { float v = 0; core_get(c, name, &v); return v; }
uint32_t h_design_id(void) { return DESIGN.id; }
