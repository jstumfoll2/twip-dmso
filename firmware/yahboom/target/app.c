/* TWIP firmware for the Yahboom SBR-STM32.
 *
 * A 200 Hz timer interrupt does all the control work: read encoders and IMU, run the
 * core, set the motors, queue telemetry.  The main loop handles commands and the key.
 *
 * The motors are off after every reset.  They run only
 *   - ARMED: KEY1 (or START on the controller, if enabled) was pressed, then the robot was held still near upright, or
 *   - TEST: a "test" or "ramp" command, limited in voltage and time.
 */
#include "app.h"

#include <math.h>
#include <string.h>

#include "board.h"
#include "link_uart.h"
#include "pad.h"
#include "phone.h"
#include "twip_core.h"

#define DEG 0.017453293f
#define GYRO_LSB (DEG / 65.5f)
#define TICK_HZ 200
#define CAL_SAMPLES 400

/* Limits. */
#define TILT_LIMIT (35.0f * DEG)
#define ARM_TILT (4.0f * DEG)
#define ARM_RATE 0.25f
/* Standing up from the stabilizers: the controller starts from this lean by itself. */
#define UP_MIN (10.0f * DEG)
#define UP_MAX (34.0f * DEG)
#define UP_TILT_LIMIT (42.0f * DEG) /* during the first UP_TIME */
#define UP_TIME (1 * TICK_HZ)
#define UP_WARN (3 * TICK_HZ / 2) /* beeps for this long before it moves */
#define SPEED_LIMIT 1.2f /* m/s: the robot was lifted or ran away */
#define TRAVEL_LIMIT 1.5f /* m from where it was armed (from the reference while driving) */
#define VBAT_ARM 10.5f
#define VBAT_CUT 9.6f /* Yahboom's own alarm level for the 3S pack */
#define TEST_VMAX 8.0f

/* How fast the commanded speeds follow the sticks. */
#define DRIVE_ACCEL 0.5f /* m/s^2 */
#define TURN_ACCEL 6.0f  /* rad/s^2 */

/* Driven against something: the robot stays far slower than the command, or it leans without
 * falling.  It then backs off, and takes no command that way until the stick is released.
 * The distance to the reference alone says little: it grew to 0.36 m in free driving. */
#define BLOCK_LAG 0.25f /* m */
#define BLOCK_SPEED 0.25f /* of the commanded speed */
#define START_TIME TICK_HZ /* to get going */
#define BLOCK_TAU (3 * TICK_HZ / 10)
#define BLOCK_LEAN (6.0f * DEG)
#define STILL_SPEED 0.05f /* m/s */
#define LAG_MAX 0.5f      /* m; the reference waits for a slow robot */
#define BLOCK_TIME (2 * TICK_HZ / 10)
#define BACK_SPEED 0.25f
#define BACK_TIME (3 * TICK_HZ / 2)

typedef enum { ST_CAL, ST_IDLE, ST_ARMING, ST_ARMED, ST_TEST, ST_RAMP } state_t;
typedef enum { STOP_NONE, STOP_USER, STOP_TILT, STOP_SPEED, STOP_TRAVEL, STOP_BATTERY, STOP_IMU, STOP_TIMING, STOP_DONE } stop_t;
static const char *const STATE_NAME[] = {"calibrating", "idle", "arming", "ARMED", "test", "ramp"};
static const char *const STOP_NAME[] = {"none", "user", "tilt", "speed", "travel", "battery", "imu", "timing", "finished"};

typedef struct __attribute__((packed)) {
    uint32_t seq, t_us;
    int32_t cl, cr;
    imu_raw_t imu;
    int16_t vl_mv, vr_mv, u_mv;
    uint16_t vbat_mv, work_us;
    uint8_t state, stop, mode, flags;
    float y[4], xhat[4], fhat[2], wnorm;
} telemetry_t;

/* One loop in the on-board recorder: enough to replay the filters and observers offline. */
typedef struct __attribute__((packed)) {
    int16_t ay, az, gx;
    int16_t cl, cr; /* counts since arming, low 16 bits */
    int16_t u_mv, vl_mv, vr_mv;
    int16_t fhat[2]; /* DMSO estimate per step, 1e-4 m/s and 1e-3 rad/s */
} capture_t;
#define CAPTURE_N 1500
static capture_t capture[CAPTURE_N];
static uint32_t cap_count; /* written since arming */
static uint32_t cap_div = 1;

static core_t core;
static volatile state_t state = ST_CAL;
static volatile stop_t last_stop;
static volatile bool stop_request, stream = true, dumping;
static float vbat;
static uint32_t ticks, imu_errors, overruns, work_max_us;
static uint8_t who;
static volatile uint32_t polls; /* main loop heartbeat: the key is read there */

/* calibration */
static int32_t cal_sum;
static int16_t cal_min, cal_max;
static uint32_t cal_n;

/* arming */
static uint32_t arm_timer, arm_still;
static bool up_on; /* setting: stand up from the stabilizers */
static volatile uint32_t up_still;
static bool from_rest;

/* test and ramp */
static float test_v[2];
static uint32_t test_left;
static int ramp_wheel, ramp_dir;
static float ramp_v, ramp_result[2];
static int32_t ramp_c0;

/* driving: settings that let the PS2 controller or the phone command the robot */
static bool pad_on, phone_on;
static pad_t pad;
static phone_t phone;
static volatile float drive_v, drive_turn;
static uint32_t block_n, back_left, driven; /* ticks commanded one way */
static float v_was;
static float v_mean; /* m/s, smoothed: a robot rocking against a wall averages zero */
static float block_dir; /* 1 or -1 after hitting something that way, 0 once the stick is released */
static volatile uint32_t bumps;

/* run statistics */
static float tilt_mean, x_last;
static uint32_t run_ticks, mean_n;

static void stop(stop_t why)
{
    motors_kill();
    last_stop = why;
    state = ST_IDLE;
}

static void start_arming(void)
{
    arm_timer = 10 * TICK_HZ;
    arm_still = up_still = 0;
    state = ST_ARMING;
}

static void calibrate(const imu_raw_t *r)
{
    if (cal_n == 0) {
        cal_sum = 0;
        cal_min = cal_max = r->gx;
    }
    cal_sum += r->gx;
    if (r->gx < cal_min) cal_min = r->gx;
    if (r->gx > cal_max) cal_max = r->gx;
    if (cal_max - cal_min > 80) { /* 1.2 deg/s: the robot is being moved, start over */
        cal_n = 0;
        return;
    }
    if (++cal_n == CAL_SAMPLES) {
        core.gyro_bias = (float)cal_sum / CAL_SAMPLES * GYRO_LSB;
        core.filter_on = false;
        cal_n = 0;
        state = ST_IDLE;
    }
}

static int16_t milli(float v) { return (int16_t)(v * 1000.0f); }

static int16_t sat16(float v) { return (int16_t)(v > 32767 ? 32767 : v < -32767 ? -32767 : v); }

static float toward(float x, float target, float step)
{
    return x < target - step ? x + step : x > target + step ? x - step : target;
}

static void drive_step(void)
{
    float v = drive_v, turn = drive_turn, dir = core.vdes < 0 ? -1.0f : 1.0f, lag = core.x1d - core.y[0];
    if (core.vdes != 0) core.x1d = core.y[0] + (lag > LAG_MAX ? LAG_MAX : lag < -LAG_MAX ? -LAG_MAX : lag);
    v_mean += (core.y[1] - v_mean) / BLOCK_TAU;
    driven = core.vdes * v_was > 0 ? driven + 1 : 0;
    v_was = core.vdes;
    bool slow = driven > START_TIME && lag * dir > BLOCK_LAG && v_mean * dir < BLOCK_SPEED * fabsf(core.vdes);
    bool leans = fabsf(core.tilt) > BLOCK_LEAN && fabsf(core.y[1]) < STILL_SPEED && fabsf(core.y[3]) < ARM_RATE;
    if (back_left || run_ticks < 2 * UP_TIME) block_n = 0;
    else if (slow || leans) block_n++;
    else block_n = 0;
    if (block_n >= BLOCK_TIME) {
        block_n = 0;
        block_dir = leans ? (core.tilt < 0 ? 1.0f : -1.0f) : dir;
        back_left = BACK_TIME;
        core.x1d = core.y[0];
        core.vdes = 0;
        bumps++;
    }
    if (back_left) {
        back_left--;
        v = -block_dir * BACK_SPEED;
        turn = 0;
    } else if (v == 0) {
        block_dir = 0;
    } else if (v * block_dir > 0) {
        v = 0;
    }
    core.vdes = toward(core.vdes, v, DRIVE_ACCEL / TICK_HZ);
    core.turn = toward(core.turn, turn, TURN_ACCEL / TICK_HZ);
}

void app_tick(void)
{
    static uint32_t t_us, cyc_prev, cyc_rem;
    static int32_t c0l, c0r;
    static int imu_bad, late;
    static uint32_t polls_seen, polls_tick;
    uint32_t cyc = board_cycles();
    cyc_rem += cyc - cyc_prev;
    cyc_prev = cyc;
    t_us += cyc_rem / (CPU_HZ / 1000000u);
    cyc_rem %= CPU_HZ / 1000000u;

    int32_t cl, cr;
    imu_raw_t imu = {0};
    encoders_read(&cl, &cr);
    bool ok = imu_read(&imu);
    /* A bus fault reads as no acknowledge; an unpowered or hung sensor as constant data. */
    ok = ok && (imu.ax | imu.ay | imu.az);
    imu_bad = ok ? 0 : imu_bad + 1;
    imu_errors += !ok;
    vbat += 0.02f * (battery_volts() - vbat);

    static meas_t m;
    if (ok) {
        /* Yahboom: forward tilt = atan2(-ay, az), forward rate = -gx.  Ours is backward. */
        m.accel_tilt = atan2f((float)imu.ay, (float)imu.az);
        m.gyro = (float)imu.gx * GYRO_LSB;
    } /* else: keep the last reading for one or two samples */
    m.cl = cl - c0l;
    m.cr = cr - c0r;

    float vl = 0, vr = 0;
    if (stop_request) {
        stop_request = false;
        if (state >= ST_ARMING)
            stop(STOP_USER);
    }
    if (imu_bad >= 3 && state >= ST_ARMING)
        stop(STOP_IMU);

    if (polls != polls_seen) {
        polls_seen = polls;
        polls_tick = ticks;
    } else if (ticks - polls_tick > TICK_HZ && state >= ST_ARMING) {
        stop(STOP_TIMING); /* main loop stuck: nobody would see the key */
    }

    switch (state) {
    case ST_CAL:
        if (ok) calibrate(&imu);
        break;
    case ST_IDLE:
        core_idle(&core, &m);
        break;
    case ST_ARMING:
        core_idle(&core, &m);
        arm_still = fabsf(core.y[2]) < ARM_TILT && fabsf(core.y[3]) < ARM_RATE ? arm_still + 1 : 0;
        up_still = up_on && fabsf(core.y[2]) > UP_MIN && fabsf(core.y[2]) < UP_MAX && fabsf(core.y[3]) < ARM_RATE ? up_still + 1 : 0;
        if (vbat < VBAT_ARM) {
            stop(STOP_BATTERY);
        } else if (arm_still >= TICK_HZ / 2 || up_still >= UP_WARN) {
            from_rest = up_still != 0;
            up_still = 0;
            c0l = cl;
            c0r = cr;
            m.cl = m.cr = 0;
            core.pos_prev = core.yaw_prev = 0;
            if (pad_on || phone_on) core.vdes = core.turn = 0;
            core_start(&core, &m);
            tilt_mean = 0;
            block_n = back_left = driven = 0;
            block_dir = v_mean = 0;
            run_ticks = mean_n = cap_count = 0;
            late = 0;
            state = ST_ARMED;
        } else if (arm_timer-- == 0) {
            stop(STOP_DONE);
        }
        break;
    case ST_ARMED: {
        if (pad_on || phone_on) drive_step();
        core_step(&core, &m);
        x_last = core.y[0];
        run_ticks++;
        if (run_ticks > 5 * TICK_HZ && core.vdes == 0 && core.turn == 0) /* standing by now: the mean tilt is the sensor offset */
            tilt_mean += (core.tilt - tilt_mean) / (float)++mean_n;
        if (fabsf(core.tilt) > (from_rest && run_ticks < UP_TIME ? UP_TILT_LIMIT : TILT_LIMIT)) stop(STOP_TILT);
        else if (fabsf(core.y[1]) > SPEED_LIMIT) stop(STOP_SPEED);
        else if (fabsf(x_last - core.x1d) > TRAVEL_LIMIT) stop(STOP_TRAVEL);
        else if (vbat < VBAT_CUT) stop(STOP_BATTERY);
        else if (late > 5) stop(STOP_TIMING);
        else {
            vl = core.vl;
            vr = core.vr;
            motors_set(vl, vr, vbat);
        }
        if (run_ticks % cap_div == 0) {
            capture_t *k = &capture[cap_count++ % CAPTURE_N];
            *k = (capture_t){imu.ay, imu.az, imu.gx, (int16_t)m.cl, (int16_t)m.cr, milli(core.u), milli(vl), milli(vr),
                             {sat16(core.fhat[0] * 1e4f), sat16(core.fhat[1] * 1e3f)}};
        }
        break;
    }
    case ST_TEST:
        core_idle(&core, &m);
        if (test_left-- == 0) {
            stop(STOP_DONE);
        } else {
            vl = test_v[0];
            vr = test_v[1];
            motors_set(vl, vr, vbat);
        }
        break;
    case ST_RAMP: {
        core_idle(&core, &m);
        int32_t moved = (ramp_wheel ? cr : cl) - ramp_c0;
        ramp_v += 0.4f / TICK_HZ;
        if (moved * ramp_dir > 8 || ramp_v > 4.0f) { /* 2 degrees of wheel */
            ramp_result[ramp_dir < 0] = ramp_v;
            ramp_v = 0;
            ramp_c0 = ramp_wheel ? cr : cl;
            if (ramp_dir < 0)
                stop(STOP_DONE);
            ramp_dir = -1;
        } else {
            *(ramp_wheel ? &vr : &vl) = (float)ramp_dir * ramp_v;
            motors_set(vl, vr, vbat);
        }
        break;
    }
    }

    uint32_t work = (board_cycles() - cyc) / (CPU_HZ / 1000000u);
    if (stream && !dumping) {
        telemetry_t t = {
            .seq = ticks, .t_us = t_us, .cl = cl, .cr = cr, .imu = imu,
            .vl_mv = milli(vl), .vr_mv = milli(vr), .u_mv = state == ST_ARMED ? milli(core.u) : 0,
            .vbat_mv = (uint16_t)(vbat * 1000.0f), .work_us = (uint16_t)work,
            .state = (uint8_t)state, .stop = (uint8_t)last_stop,
            .mode = (uint8_t)(core.est | core.fb << 1 | core.ctl << 2), .flags = (uint8_t)((ok ? 0 : 1) | (key_down() ? 2 : 0)),
            .fhat = {core.fhat[0], core.fhat[1]}, .wnorm = state == ST_ARMED ? core_wnorm(&core) : 0,
        };
        memcpy(t.y, core.y, sizeof t.y);
        memcpy(t.xhat, core.xhat, sizeof t.xhat);
        link_send(FRAME_TELEMETRY, &t, sizeof t);
    }
    work = (board_cycles() - cyc) / (CPU_HZ / 1000000u);
    if (work > work_max_us) work_max_us = work;
    ticks++;
    if (board_tick_late()) {
        overruns++;
        late++;
    } else {
        late = 0;
    }
}

/* ------------------------------------------------------------------ text output */

static char out[200];
static unsigned out_n;

static void put(const char *s)
{
    while (*s && out_n < sizeof out) out[out_n++] = *s++;
}

static void put_num(float v, int decimals)
{
    char b[16];
    int n = 0;
    if (!isfinite(v) || fabsf(v) > 1e6f) {
        put("?");
        return;
    }
    if (v < 0) {
        put("-");
        v = -v;
    }
    float scale = 1;
    for (int i = 0; i < decimals; i++) scale *= 10;
    uint32_t whole = (uint32_t)v, frac = (uint32_t)((v - (float)whole) * scale + 0.5f);
    if (frac >= (uint32_t)scale) {
        whole++;
        frac -= (uint32_t)scale;
    }
    for (int i = 0; i < decimals; i++, frac /= 10) b[n++] = (char)('0' + frac % 10);
    if (decimals) b[n++] = '.';
    do b[n++] = (char)('0' + whole % 10); while (whole /= 10);
    char r[2] = {0, 0};
    while (n) {
        r[0] = b[--n];
        put(r);
    }
}

static void put_hex(uint32_t v, int digits)
{
    char r[2] = {0, 0};
    while (digits--) {
        r[0] = "0123456789abcdef"[(v >> (4 * digits)) & 15];
        put(r);
    }
}

static void send_text(void)
{
    while (!link_send(FRAME_TEXT, out, (uint8_t)out_n)) delay_us(500);
    out_n = 0;
}

static void say(const char *s)
{
    put(s);
    send_text();
}

/* ------------------------------------------------------------------ saved settings */

static const char *const SAVED[] = {"est", "fb", "ctl", "k1", "k2", "k3", "k4", "ky1", "ky2", "trim", "dz", "vmax", "pad", "up", "phone", "drag"};
#define SAVED_N (sizeof SAVED / sizeof *SAVED)
#define SAVE_MAGIC 0x54574950u

static bool app_set(const char *name, float v)
{
    bool up = !strcmp(name, "up");
    bool ph = !strcmp(name, "phone");
    if (!up && !ph && strcmp(name, "pad")) return core_set(&core, name, v);
    if (v != 0 && v != 1) return false;
    if (up) {
        up_on = v == 1;
        return true;
    }
    *(ph ? &phone_on : &pad_on) = v == 1;
    core.vdes = core.turn = 0;
    return true;
}

static float app_get(const char *name)
{
    float v = pad_on;
    if (!strcmp(name, "up")) return up_on;
    if (!strcmp(name, "phone")) return phone_on;
    if (strcmp(name, "pad")) core_get(&core, name, &v);
    return v;
}

static uint32_t checksum(const uint32_t *w, uint32_t n)
{
    uint32_t h = 2166136261u;
    while (n--) h = (h ^ *w++) * 16777619u;
    return h;
}

static bool settings_save(void)
{
    uint32_t w[SAVED_N + 3] = {SAVE_MAGIC, DESIGN.id};
    for (unsigned i = 0; i < SAVED_N; i++) {
        float v = app_get(SAVED[i]);
        memcpy(&w[2 + i], &v, 4);
    }
    w[SAVED_N + 2] = checksum(w, SAVED_N + 2);
    return flash_save(w, SAVED_N + 3);
}

/* Settings saved under another design are ignored: their gains belong to other parameters. */
static int settings_load(void)
{
    const uint32_t *w = flash_saved();
    if (w[0] != SAVE_MAGIC || w[SAVED_N + 2] != checksum(w, SAVED_N + 2))
        return 0;
    if (w[1] != DESIGN.id)
        return -1;
    for (unsigned i = 0; i < SAVED_N; i++) {
        float v;
        memcpy(&v, &w[2 + i], 4);
        app_set(SAVED[i], v);
    }
    return 1;
}

/* ------------------------------------------------------------------ commands */

static bool number(const char *s, float *v)
{
    if (!s) return false;
    float sign = 1, x = 0, f = 0.1f;
    bool digits = false;
    if (*s == '-' || *s == '+') sign = *s++ == '-' ? -1.0f : 1.0f;
    for (; *s >= '0' && *s <= '9'; s++, digits = true) x = x * 10 + (float)(*s - '0');
    if (*s == '.')
        for (s++; *s >= '0' && *s <= '9'; s++, digits = true, f *= 0.1f) x += f * (float)(*s - '0');
    *v = sign * x;
    return digits && !*s;
}

static char *word(char **s)
{
    char *p = *s;
    while (*p == ' ') p++;
    if (!*p) return 0;
    char *w = p;
    while (*p && *p != ' ') p++;
    if (*p) *p++ = 0;
    *s = p;
    return w;
}

static void status(void)
{
    put("state ");
    put(STATE_NAME[state]);
    put(", last stop ");
    put(STOP_NAME[last_stop]);
    put(", battery ");
    put_num(vbat, 2);
    put(" V, tilt ");
    put_num(core.y[2] / DEG, 2);
    put(" deg, gyro bias ");
    put_num(core.gyro_bias / DEG, 3);
    put(" deg/s");
    send_text();
    put("loop max ");
    put_num((float)work_max_us, 0);
    put(" us of 5000, overruns ");
    put_num((float)overruns, 0);
    put(", imu errors ");
    put_num((float)imu_errors, 0);
    put(", frames dropped ");
    put_num((float)link_dropped(), 0);
    put(", imu id 0x");
    put_hex(who, 2);
    put(", design ");
    put_hex(DESIGN.id, 8);
    send_text();
    for (unsigned i = 0; i < SAVED_N; i++) {
        put(SAVED[i]);
        put("=");
        put_num(app_get(SAVED[i]), 4);
        put(" ");
    }
    send_text();
    if (mean_n > TICK_HZ) {
        put("last run: ");
        put_num((float)run_ticks / TICK_HZ, 1);
        put(" s, mean tilt ");
        put_num(tilt_mean / DEG, 2);
        put(" deg (\"autotrim\" removes it)");
        send_text();
    }
}

static void pad_status(void)
{
    float v, turn;
    pad_drive(&pad, &v, &turn);
    put(pad.ok ? "controller ok" : "no stick data");
    put(", id 0x");
    put_hex(pad.id, 2);
    put(", buttons 0x");
    put_hex(pad.buttons, 4);
    put(", sticks ");
    put_num(pad.lx, 0);
    put(" ");
    put_num(pad.ly, 0);
    put(" ");
    put_num(pad.rx, 0);
    put(" ");
    put_num(pad.ry, 0);
    put(", forward ");
    put_num(v, 2);
    put(" m/s, turn left ");
    put_num(turn, 2);
    put(pad_on ? " rad/s, driving on" : " rad/s, driving off");
    put(", readings ");
    put_num((float)pad.good, 0);
    put(" good ");
    put_num((float)pad.bad, 0);
    put(" bad");
    send_text();
}

static void command(char *line)
{
    char *w = word(&line), *a = word(&line), *b = word(&line), *c = word(&line);
    float v, v2;
    if (!w) return;
    if (!strcmp(w, "stop")) {
        stop_request = true;
        say("stopping");
        return;
    }
    if (!strcmp(w, "status")) {
        status();
        return;
    }
    if (!strcmp(w, "stream") && a) {
        stream = !strcmp(a, "on");
        say(stream ? "stream on" : "stream off");
        return;
    }
    if (!strcmp(w, "set") && a && number(b, &v)) {
        bool live = !strcmp(a, "vdes") || !strcmp(a, "turn") || !strcmp(a, "trim");
        if (state != ST_IDLE && !live) {
            say("error: only vdes, turn and trim can change while running");
            return;
        }
        if ((pad_on || phone_on) && (!strcmp(a, "vdes") || !strcmp(a, "turn"))) {
            say("error: the controller or phone drives, \"set pad 0\" and \"set phone 0\" first");
            return;
        }
        say(app_set(a, v) ? "ok" : "error: unknown setting or value out of range");
        return;
    }
    if (!strcmp(w, "pad")) {
        pad_status();
        return;
    }
    if (state != ST_IDLE) {
        say("error: not idle");
        return;
    }
    if (!strcmp(w, "zero")) {
        /* The robot is held at its balance point: the present tilt is the sensor offset. */
        float trim = core.trim + core.y[2];
        if (!core_set(&core, "trim", trim)) {
            say("error: more than 20 deg from upright");
            return;
        }
        core.filter_on = false;
        say("ok, tilt zeroed");
    } else if (!strcmp(w, "autotrim")) {
        if (mean_n < TICK_HZ || !core_set(&core, "trim", core.trim + tilt_mean)) {
            say("error: needs a run of at least 6 s");
            return;
        }
        mean_n = 0;
        core.filter_on = false;
        say("ok, mean tilt of the last run added to trim");
    } else if (!strcmp(w, "cal")) {
        state = ST_CAL;
        say("keep the robot still");
    } else if (!strcmp(w, "save")) {
        say(settings_save() ? "ok, saved" : "error: flash write failed");
    } else if (!strcmp(w, "defaults")) {
        float bias = core.gyro_bias;
        irq_off();
        core_init(&core);
        core.gyro_bias = bias;
        irq_on();
        say("ok, design values restored (not saved)");
    } else if (!strcmp(w, "capdiv") && number(a, &v) && v >= 1 && v <= 20) {
        cap_div = (uint32_t)v;
        cap_count = 0;
        say("ok");
    } else if (!strcmp(w, "test") && a && number(b, &v) && fabsf(v) <= TEST_VMAX && number(c, &v2) && v2 > 0 && v2 <= 10) {
        test_v[0] = a[0] != 'r' ? v : 0;
        test_v[1] = a[0] != 'l' ? v : 0;
        test_left = (uint32_t)(v2 * TICK_HZ);
        state = ST_TEST;
        say("ok");
    } else if (!strcmp(w, "ramp") && a && (a[0] == 'l' || a[0] == 'r')) {
        ramp_wheel = a[0] == 'r';
        ramp_dir = 1;
        ramp_v = 0;
        int32_t cl, cr;
        irq_off();
        encoders_read(&cl, &cr);
        ramp_c0 = ramp_wheel ? cr : cl;
        state = ST_RAMP;
        irq_on();
        say("ok");
    } else if (!strcmp(w, "dump")) {
        dumping = true;
        uint32_t n = cap_count < CAPTURE_N ? cap_count : CAPTURE_N, first = cap_count - n;
        for (uint32_t i = 0; i < n; i += 10) {
            struct __attribute__((packed)) { uint16_t i, n, div; capture_t k[10]; } f = {(uint16_t)i, (uint16_t)n, (uint16_t)cap_div, {{0}}};
            uint32_t m = n - i < 10 ? n - i : 10;
            for (uint32_t j = 0; j < m; j++) f.k[j] = capture[(first + i + j) % CAPTURE_N];
            while (!link_send(FRAME_CAPTURE, &f, (uint8_t)(6 + m * sizeof(capture_t)))) delay_us(500);
        }
        dumping = false;
        say("dump done");
    } else {
        say("error: unknown command. status stop stream set zero autotrim cal save defaults capdiv test ramp dump pad");
    }
}

static void beep(uint32_t ms)
{
    buzzer(true);
    delay_us(ms * 1000);
    buzzer(false);
}

void app_init(void)
{
    board_init();
    led(false);
    buzzer(false);
    link_init();
    irq_on();
    core_init(&core);
    int loaded = settings_load();
    delay_us(50000);
    if (!imu_init(&who)) {
        for (;;) { /* nothing can run without the IMU */
            say("error: no answer from the MPU6050 on PB11/PB10");
            beep(50);
            delay_us(2000000);
        }
    }
    vbat = battery_volts();
    if (board_watchdog_reset())
        say("warning: the watchdog reset the board");
    say(loaded > 0 ? "twip ready, saved settings loaded" : loaded < 0 ? "twip ready, saved settings ignored: they belong to another design" : "twip ready, design settings");
    say("keep the robot still for 2 s");
    watchdog_start();
    board_start_tick(TICK_HZ);
}

/* The PS2 controller, or else the phone, drives.  START or GO arms like KEY1, SELECT or
 * STOP cuts the motors.  Without fresh commands, or until they have been zero once after
 * arming, the robot stands still. */
static void drive_update(uint32_t t)
{
    static bool pad_was, phone_was, centered;
    static uint32_t report_t;
    float v, turn;
    pad_poll(&pad);
    phone_poll(&phone, t, TICK_HZ);
    if (pad.ok != pad_was) say(pad.ok ? "controller connected" : "controller lost");
    if (phone.ok != phone_was) say(phone.ok ? "phone connected" : "phone lost");
    pad_was = pad.ok;
    phone_was = phone.ok;
    static uint32_t bumps_said;
    if (bumps != bumps_said) {
        bumps_said = bumps;
        say("blocked: backing off");
    }

    bool by_pad = pad_on && pad.ok, by_phone = !by_pad && phone_on && phone.ok;
    pad_drive(&pad, &v, &turn);
    if (!by_pad) {
        v = by_phone ? phone.v : 0;
        turn = by_phone ? phone.turn : 0;
    }
    if (!(by_pad || by_phone) || state != ST_ARMED)
        centered = false;
    else if (v == 0 && turn == 0)
        centered = true;
    drive_v = centered ? v : 0;
    drive_turn = centered ? turn : 0;

    if ((pad_on && pad.pressed & PAD_SELECT) || (phone_on && phone.stop))
        stop_request = true;
    else if (((pad_on && pad.pressed & PAD_START) || (phone_on && phone.go)) && state == ST_IDLE)
        start_arming();
    if (phone_on && t - report_t >= TICK_HZ / 2) {
        report_t = t;
        phone_report(state, last_stop, vbat, core.y[2] / DEG, state == ST_ARMED ? core.y[0] : 0);
    }
}

static void report_ramp(void)
{
    put("breakaway forward ");
    put_num(ramp_result[0], 2);
    put(" V, backward ");
    put_num(ramp_result[1], 2);
    put(" V (4.00 = did not move)");
    send_text();
}

void app_poll(void)
{
    static bool key_was;
    static state_t was = ST_CAL;
    static uint32_t key_t, pad_t0;
    polls++;
    char *line = link_line();
    if (line) command(line);

    uint32_t t = ticks;
    if (t - pad_t0 >= TICK_HZ / 50) { /* right after a tick: it fits before the next one */
        pad_t0 = t;
        drive_update(t);
    }
    bool key = key_down();
    if (key != key_was && t - key_t > TICK_HZ / 20) { /* 50 ms debounce */
        key_was = key;
        key_t = t;
        if (key && state >= ST_ARMING) {
            stop_request = true;
        } else if (key && state == ST_IDLE) {
            start_arming();
        }
    }
    state_t now = state;
    if (now != was) {
        put("state ");
        put(STATE_NAME[now]);
        if (now == ST_IDLE && was != ST_CAL) {
            put(", stop: ");
            put(STOP_NAME[last_stop]);
        }
        send_text();
        if (was == ST_RAMP && last_stop == STOP_DONE) report_ramp();
        if (now == ST_ARMED) beep(60);
        if (was == ST_CAL) beep(30);
        if (was == ST_ARMED) beep(300);
        was = now;
    }
    /* LED: fast blink = calibrating, slow = idle, double speed = arming, on = armed. */
    uint32_t period = now == ST_CAL ? 20 : now == ST_ARMING ? 50 : 200;
    led(now >= ST_ARMED || t % period < period / 2);
    /* Low battery: chirp every 2 s. */
    if (now == ST_ARMING && up_still) /* about to stand up: three beeps a second */
        buzzer(up_still % 66 < 30);
    else
        buzzer(now < ST_ARMED && vbat < VBAT_ARM && t % 400 < 10);
}
