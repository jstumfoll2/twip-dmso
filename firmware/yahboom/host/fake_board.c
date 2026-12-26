/* Replaces target/board.c and target/link_uart.c on this computer, so the whole
 * application (state machine, limits, commands, telemetry) runs against a simulated
 * robot.  Driven from Python, see AppInLoop in src/twip/firmware.py. */
#include <string.h>

#include "app.h"
#include "board.h"
#include "link_uart.h"

typedef struct {
    int32_t cl, cr;
    int16_t imu[6];
    float vbat;
    int32_t imu_ok, key;
    /* outputs */
    float vl, vr;
    int32_t motors_on, buzzer, led;
    uint8_t pad[9]; /* what the PS2 receiver answers; zeros = nothing connected */
} fake_t;

fake_t fake = {.vbat = 12.0f, .imu_ok = 1};

static uint8_t tx[1 << 20];
static uint32_t tx_n;
static char line[80];
static bool have_line;
static uint32_t cycles;
static uint32_t saved[64];

void board_init(void) {}
void board_start_tick(uint32_t hz) { (void)hz; }
bool board_tick_late(void) { return false; }
bool board_watchdog_reset(void) { return false; }
uint32_t board_cycles(void) { return cycles; }
void irq_off(void) {}
void irq_on(void) {}
void watchdog_start(void) {}
void watchdog_feed(void) {}
void delay_us(uint32_t us) { (void)us; }

void motors_kill(void) { fake.vl = fake.vr = 0; fake.motors_on = 0; }
void motors_set(float vl, float vr, float vbat)
{
    float top = 0.98f * vbat;
    fake.vl = vl > top ? top : vl < -top ? -top : vl;
    fake.vr = vr > top ? top : vr < -top ? -top : vr;
    fake.motors_on = 1;
}
void encoders_read(int32_t *l, int32_t *r) { *l = fake.cl; *r = fake.cr; }
bool imu_init(uint8_t *who) { *who = 0x68; return true; }
bool imu_read(imu_raw_t *r) { memcpy(r, fake.imu, sizeof *r); return fake.imu_ok; }
float battery_volts(void) { return fake.vbat; }
bool key_down(void) { return fake.key; }
void pad_transfer(const uint8_t *to, uint8_t *rx, int n) { (void)to; memcpy(rx, fake.pad, (size_t)n); }
void led(bool on) { fake.led = on; }
void buzzer(bool on) { fake.buzzer = on; }
bool flash_save(const uint32_t *w, uint32_t n) { memcpy(saved, w, 4 * n); return true; }
const uint32_t *flash_saved(void) { return saved; }

void link_init(void) {}
uint32_t link_dropped(void) { return 0; }
bool link_send(uint8_t type, const void *p, uint8_t len)
{
    if (tx_n + len + 2u > sizeof tx) tx_n = 0;
    tx[tx_n++] = type;
    tx[tx_n++] = len;
    memcpy(tx + tx_n, p, len);
    tx_n += len;
    return true;
}
char *link_line(void)
{
    if (!have_line) return 0;
    have_line = false;
    return line;
}

static const char *phone_in = "";
static char phone_out[4096];
static uint32_t phone_out_n;
int phone_getc(void) { return *phone_in ? (unsigned char)*phone_in++ : -1; }
void phone_write(const char *s, unsigned n)
{
    if (phone_out_n + n > sizeof phone_out) phone_out_n = 0;
    memcpy(phone_out + phone_out_n, s, n);
    phone_out_n += n;
}

/* Python side */
void h_phone(const char *s) { static char b[256]; strncpy(b, s, sizeof b - 1); phone_in = b; }
uint32_t h_phone_take(char *to) { uint32_t n = phone_out_n; memcpy(to, phone_out, n); phone_out_n = 0; return n; }
fake_t *h_fake(void) { return &fake; }
void h_command(const char *s) { strncpy(line, s, sizeof line - 1); have_line = true; }
void h_tick(void) { cycles += CPU_HZ / 200; app_tick(); }
uint32_t h_take(uint8_t *to) { uint32_t n = tx_n; memcpy(to, tx, n); tx_n = 0; return n; }
