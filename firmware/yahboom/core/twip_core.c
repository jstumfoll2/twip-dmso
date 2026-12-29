#include "twip_core.h"

#include <math.h>
#include <string.h>

#define D (&DESIGN)

static float clampf(float v, float lim)
{
    return v > lim ? lim : (v < -lim ? -lim : v);
}

static float dot4(const float a[N], const float b[N])
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

void core_init(core_t *c)
{
    memset(c, 0, sizeof *c);
    c->est = EST_COMP;
    c->fb = FB_FILTER;
    c->ctl = CTL_LQR;
    memcpy(c->K, D->K, sizeof c->K);
    memcpy(c->Kyaw, D->Kyaw, sizeof c->Kyaw);
    c->vmax = 8.0f;
}

/* ------------------------------------------------------------------ filters */

/* Complementary filter and tilt-corrected encoders (ComplementaryEstimator). */
static void comp_filter(core_t *c, const meas_t *m, float pos, float vel)
{
    float acc = m->accel_tilt - c->trim, rate = m->gyro - c->gyro_bias;
    if (!c->filter_on) {
        c->tilt = acc;
        c->filter_on = true;
    } else {
        c->tilt = D->alpha * (c->tilt + rate * D->dt) + (1.0f - D->alpha) * acc;
    }
    c->y[0] = pos - D->r * c->tilt;
    c->y[1] = vel - D->r * rate;
    c->y[2] = c->tilt;
    c->y[3] = rate;
}

/* Kalman filter with the constant gain its covariance converges to (KalmanEstimator). */
static void kalman(core_t *c, const float z[N])
{
    float xp[N], e[N];
    for (int i = 0; i < N; i++)
        xp[i] = dot4(D->F[i], c->xk) + D->G[i] * c->u_prev;
    for (int i = 0; i < N; i++)
        e[i] = z[i] - dot4(D->H[i], xp) - D->Dv[i] * c->u_prev;
    for (int i = 0; i < N; i++)
        c->xk[i] = xp[i] + dot4(D->L[i], e);
}

/* ------------------------------------------------------------------ DMSO */

/* Chapter 3 observer: process y_k and u_k, leave xhat_{k+1} in c->xhat. */
static void dmso_step(core_t *c, const float y[N], float u)
{
    float e[N], xn[N], phi[NPHI];
    for (int i = 0; i < N; i++)
        e[i] = y[i] - c->xhat[i];
    if (c->have_phi) {
        float keep = 1.0f - D->gamma * D->kappa;
        for (int i = 0; i < NPHI; i++) {
            float g = D->gamma * c->phi_prev[i];
            c->W[i][0] = keep * c->W[i][0] + g * e[1];
            c->W[i][1] = keep * c->W[i][1] + g * e[3];
        }
    }
    phi[0] = 1.0f;
    for (int i = 0; i < N; i++)
        phi[i + 1] = tanhf(y[i] / D->scale[i]);
    c->fhat[0] = c->fhat[1] = 0.0f;
    for (int i = 0; i < NPHI; i++) {
        c->fhat[0] += c->W[i][0] * phi[i];
        c->fhat[1] += c->W[i][1] * phi[i];
    }
    for (int i = 0; i < N; i++)
        xn[i] = dot4(D->F[i], c->xhat) + D->G[i] * u + dot4(D->Km[i], e);
    xn[1] += c->fhat[0];
    xn[3] += c->fhat[1];
    memcpy(c->xhat, xn, sizeof xn);
    memcpy(c->phi_prev, phi, sizeof phi);
    c->have_phi = true;
}

/* ------------------------------------------------------------------ controllers */

static float lqr(const core_t *c, const float x[N])
{
    float drag = c->drag * clampf(c->vdes * 10.0f, 1.0f); /* in full from 0.1 m/s */
    float e[N] = {x[0] - c->x1d, x[1] - c->vdes, x[2] - D->th_ss * c->vdes - D->drag_tilt * drag, x[3]};
    return D->u_ss * c->vdes + drag - dot4(c->K, e);
}

static float net_forward(net_t *n, int k, const float P[NN_IN])
{
    float out = 0.0f;
    for (int j = 0; j < NN_H1; j++) {
        float a = 0.0f;
        for (int i = 0; i < NN_IN; i++)
            a += D->V[k][i][j] * P[i];
        n->s1[j] = tanhf(a);
    }
    for (int j = 0; j < NN_H2; j++) {
        float a = 0.0f;
        for (int i = 0; i < NN_H1; i++)
            a += n->W1[i][j] * n->s1[i];
        n->a2[j] = a;
        n->s2[j] = tanhf(a);
        n->ds2[j] = 1.0f - n->s2[j] * n->s2[j];
        out += n->W2[j] * n->s2[j];
    }
    return out;
}

static void net_update(net_t *n, float rho, float g1, float g2)
{
    float dt = D->dt;
    for (int j = 0; j < NN_H2; j++) {
        float lam = n->s2[j] - n->ds2[j] * n->a2[j];
        float back = rho * n->ds2[j] * n->W2[j]; /* uses W2 before its update */
        n->W2[j] += dt * g2 * (lam * rho - D->k2 * n->W2[j]);
        for (int i = 0; i < NN_H1; i++)
            n->W1[i][j] += dt * g1 * (n->s1[i] * back - D->k1 * n->W1[i][j]);
    }
}

/* Chapter 6 controller, flat output (CommandFilteredBackstepping, output="flat").
 * The nominal LQR term cancels from u, so it is not computed. */
static float backstepping(core_t *c, const float x[N])
{
    bool nn = c->ctl == CTL_CFB_NN;
    float (*q)[2] = c->q;
    float z1 = (x[0] - D->b * x[2]) - (c->x1d - D->b * D->th_ss * c->vdes);
    float z2 = (x[1] - D->b * x[3]) - q[0][0];
    float z3 = x[2] - q[1][0];
    float z4 = x[3] - q[2][0];
    float n1 = 0.0f, n2 = 0.0f;
    if (nn) {
        float P1[NN_IN] = {x[1], x[2], x[3], q[0][1], 1.0f};
        float P2[NN_IN] = {x[1], x[2], x[3], q[2][1], 1.0f};
        n1 = net_forward(&c->nn[0], 0, P1);
        n2 = net_forward(&c->nn[1], 1, P2);
    }
    float F1 = D->a1 * x[1] + D->a4 * x[3] - q[0][1] + n1;
    float F2 = D->A3 * x[1] + D->A4 * x[2] + D->A33 * x[3] - q[2][1] + n2;
    float u = (-F2 - D->c[3] * z4 - z3) / D->B2;
    float al[3];
    al[0] = c->vdes - D->c[0] * z1;
    al[1] = (-F1 - D->c[1] * z2 - z1) / D->a2;
    al[2] = q[1][1] - D->c[2] * z3 - (D->a2 / D->w) * z2;
    for (int i = 0; i < 3; i++) {
        float p = q[i][0], v = q[i][1];
        q[i][0] = D->filt_Ad[i][0][0] * p + D->filt_Ad[i][0][1] * v + D->filt_Bd[i][0] * al[i];
        q[i][1] = D->filt_Ad[i][1][0] * p + D->filt_Ad[i][1][1] * v + D->filt_Bd[i][1] * al[i];
    }
    if (nn) {
        net_update(&c->nn[0], z2, D->g1, D->g2);
        net_update(&c->nn[1], D->w * z4, D->g1 / D->w, D->g2 / D->w);
    }
    return u;
}

/* ------------------------------------------------------------------ sequencing */

static float position(const meas_t *m)
{
    return 0.5f * D->m_per_count * (float)(m->cl + m->cr);
}

static float yaw_position(const meas_t *m) /* half the wheel travel difference */
{
    return 0.5f * D->m_per_count * (float)(m->cr - m->cl);
}

void core_idle(core_t *c, const meas_t *m)
{
    float pos = position(m), yaw = yaw_position(m);
    if (!c->filter_on) /* first sample after reset: no velocity yet */
        c->pos_prev = pos;
    comp_filter(c, m, pos, (pos - c->pos_prev) / D->dt);
    c->pos_prev = pos;
    c->yaw_prev = yaw;
    c->u = c->vl = c->vr = c->u_prev = 0.0f;
}

void core_start(core_t *c, const meas_t *m)
{
    core_idle(c, m);
    memcpy(c->xk, c->y, sizeof c->xk);
    memcpy(c->xhat, c->y, sizeof c->xhat);
    memset(c->W, 0, sizeof c->W);
    memset(c->fhat, 0, sizeof c->fhat);
    c->have_phi = false;
    c->x1d = c->yaw_ref = 0.0f;
    c->q[0][0] = c->y[1] - D->b * c->y[3];
    c->q[1][0] = c->y[2];
    c->q[2][0] = c->y[3];
    c->q[0][1] = c->q[1][1] = c->q[2][1] = 0.0f;
    for (int k = 0; k < 2; k++) {
        memset(&c->nn[k], 0, sizeof c->nn[k]);
        memcpy(c->nn[k].W1, D->W10[k], sizeof c->nn[k].W1);
    }
    c->started = false;
}

void core_step(core_t *c, const meas_t *m)
{
    float pos = position(m), yaw = yaw_position(m);
    float vel = (pos - c->pos_prev) / D->dt, yaw_vel = (yaw - c->yaw_prev) / D->dt;
    c->pos_prev = pos;
    c->yaw_prev = yaw;

    comp_filter(c, m, pos, vel);
    if (c->est == EST_KALMAN) {
        float z[N] = {pos, vel, m->accel_tilt - c->trim, m->gyro - c->gyro_bias};
        kalman(c, z);
        memcpy(c->y, c->xk, sizeof c->y);
    }
    if (!c->started) { /* the observer starts at the first measured state */
        memcpy(c->xhat, c->y, sizeof c->xhat);
        c->started = true;
    }
    /* c->xhat was computed from data up to the previous sample. */
    const float *x = c->fb == FB_DMSO ? c->xhat : c->y;
    float u = c->ctl == CTL_LQR ? lqr(c, x) : backstepping(c, x);
    u = clampf(u, c->vmax);
    dmso_step(c, c->y, u);
    c->x1d += c->vdes * D->dt;
    c->u = c->u_prev = u;

    /* Heading: hold yaw_ref, which moves at the commanded turn rate.  It never runs far
     * ahead of a blocked wheel, so the robot does not whip round when it comes free. */
    float yaw_rate = c->turn * D->half_track;
    float ud = clampf(D->u_ss * yaw_rate - c->Kyaw[0] * (yaw - c->yaw_ref) - c->Kyaw[1] * (yaw_vel - yaw_rate), 2.0f);
    if (yaw_rate != 0.0f)
        c->yaw_ref = yaw + clampf(c->yaw_ref + yaw_rate * D->dt - yaw, 0.05f);
    float vl = u - ud, vr = u + ud;
    c->vl = vl + c->deadzone * clampf(vl * 5.0f, 1.0f); /* full compensation above 0.2 V */
    c->vr = vr + c->deadzone * clampf(vr * 5.0f, 1.0f);
}

float core_wnorm(const core_t *c)
{
    float s = 0.0f;
    for (int i = 0; i < NPHI; i++)
        s += c->W[i][0] * c->W[i][0] + c->W[i][1] * c->W[i][1];
    return sqrtf(s);
}

/* ------------------------------------------------------------------ tunables */

static float *tunable(core_t *c, const char *s)
{
    static const char *const names[] = {"k1", "k2", "k3", "k4", "ky1", "ky2", "trim",
                                        "bias", "dz", "drag", "vmax", "vdes", "turn"};
    float *const p[] = {&c->K[0], &c->K[1], &c->K[2], &c->K[3], &c->Kyaw[0], &c->Kyaw[1],
                        &c->trim, &c->gyro_bias, &c->deadzone, &c->drag, &c->vmax, &c->vdes, &c->turn};
    for (unsigned i = 0; i < sizeof names / sizeof *names; i++)
        if (!strcmp(s, names[i]))
            return p[i];
    return 0;
}

bool core_set(core_t *c, const char *name, float v)
{
    float *p = tunable(c, name);
    if (!isfinite(v))
        return false;
    if (!strcmp(name, "est") && (v == 0 || v == 1)) {
        c->est = (est_t)(int)v;
        return true;
    }
    if (!strcmp(name, "fb") && (v == 0 || v == 1)) {
        c->fb = (fb_t)(int)v;
        return true;
    }
    if (!strcmp(name, "ctl") && (v == 0 || v == 1 || v == 2)) {
        c->ctl = (ctl_t)(int)v;
        return true;
    }
    if (!p)
        return false;
    if ((p == &c->vmax && (v < 0 || v > 11)) || (p == &c->deadzone && (v < 0 || v > 3)) || (p == &c->drag && (v < 0 || v > 1)) ||
        (p == &c->vdes && fabsf(v) > 0.5f) || (p == &c->turn && fabsf(v) > 2.0f) || (p == &c->trim && fabsf(v) > 0.35f))
        return false;
    *p = v;
    return true;
}

bool core_get(const core_t *c, const char *name, float *v)
{
    if (!strcmp(name, "est"))
        *v = (float)c->est;
    else if (!strcmp(name, "fb"))
        *v = (float)c->fb;
    else if (!strcmp(name, "ctl"))
        *v = (float)c->ctl;
    else {
        const float *p = tunable((core_t *)c, name);
        if (!p)
            return false;
        *v = *p;
    }
    return true;
}
