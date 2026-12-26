/* Portable controller and observer core for the TWIP robot.
 *
 * No hardware access and no allocation: the same source is compiled into the STM32
 * firmware and into a shared library that tests/test_yahboom_firmware.py checks against
 * the Python implementation in src/twip.
 *
 * Frame (the thesis frame): x forward, theta positive when the body leans BACKWARD,
 * voltage positive drives forward.  Encoders read x/r + theta.
 */
#ifndef TWIP_CORE_H
#define TWIP_CORE_H

#include <stdbool.h>
#include <stdint.h>

#define N 4      /* x, xdot, theta, thetadot */
#define NPHI 5   /* [1, tanh(y/s)] */
#define NN_IN 5
#define NN_H1 10
#define NN_H2 8

typedef enum { EST_COMP = 0, EST_KALMAN = 1 } est_t;
typedef enum { FB_FILTER = 0, FB_DMSO = 1 } fb_t;
typedef enum { CTL_LQR = 0, CTL_CFB = 1, CTL_CFB_NN = 2 } ctl_t;

/* Constants computed by scripts/gen_yahboom_firmware.py from robot.json. */
typedef struct {
    uint32_t id; /* checksum of the numbers below: ties a log to a design */
    float dt, r, m_per_count, alpha, half_track;
    float F[N][N], G[N];
    float K[N], Kyaw[2];
    float th_ss, u_ss; /* tilt and voltage per m/s of steady forward speed */
    float drag_tilt;   /* rad of lean per V of drag */
    /* DMSO */
    float Km[N][N], gamma, kappa, scale[N];
    /* steady-state Kalman filter */
    float L[N][N], H[N][N], Dv[N];
    /* command-filtered backstepping, flat output */
    float a1, a2, a4, b, w, A3, A4, A33, B2;
    float c[4], filt_Ad[3][2][2], filt_Bd[3][2];
    float g1, g2, k1, k2; /* learning rates of network one; network two uses g/w */
    float V[2][NN_IN][NN_H1], W10[2][NN_H1][NN_H2];
} design_t;

extern const design_t DESIGN;

typedef struct {
    float s1[NN_H1], a2[NN_H2], s2[NN_H2], ds2[NN_H2];
    float W1[NN_H1][NN_H2], W2[NN_H2];
} net_t;

typedef struct {
    /* settings, change only while disarmed (except vdes, turn and trim) */
    est_t est;
    fb_t fb;
    ctl_t ctl;
    float K[N], Kyaw[2];
    float trim;     /* rad, subtracted from the accelerometer tilt */
    float gyro_bias; /* rad/s */
    float deadzone; /* V added in the direction of the command */
    float vmax;     /* V, limit on the command before deadzone compensation */
    float drag;     /* V that rolling resistance takes, for the LQR feedforward while driving */
    float vdes;     /* m/s */
    float turn;     /* rad/s, positive to the left (counterclockwise from above) */

    /* state */
    bool filter_on, started;
    float tilt;     /* complementary filter */
    float pos_prev, yaw_prev;
    float xk[N];    /* Kalman */
    float xhat[N], W[NPHI][2], phi_prev[NPHI], fhat[2];
    bool have_phi;
    float x1d, yaw_ref; /* where it should be: m along the path, m of half wheel difference */
    float q[3][2];
    net_t nn[2];
    float u_prev;

    /* outputs */
    float y[N];     /* filter output */
    float u;        /* mean motor command, V, before deadzone compensation */
    float vl, vr;   /* V per motor, after compensation */
} core_t;

typedef struct {
    float accel_tilt; /* rad, backward positive */
    float gyro;       /* rad/s, backward positive */
    int32_t cl, cr;   /* encoder counts since power-up, forward positive */
} meas_t;

void core_init(core_t *c);
/* Start the observers and controllers from the present measurement. */
void core_start(core_t *c, const meas_t *m);
/* Tilt filter only: call every loop while the motors are off. */
void core_idle(core_t *c, const meas_t *m);
/* One control step. Results in c->u, c->vl, c->vr. */
void core_step(core_t *c, const meas_t *m);
/* ||W||_F of the DMSO (Appendix A asks for it in the log). */
float core_wnorm(const core_t *c);

/* Tunables by name, shared by the serial console and the host tests. */
bool core_set(core_t *c, const char *name, float value);
bool core_get(const core_t *c, const char *name, float *value);

#endif
