#include "board.h"

#include "app.h"
#include "stm32f103.h"

#define PWM_TOP 2880u /* 25 kHz */
#define SCL (1u << 11)
#define SDA (1u << 10)
#define SAVE_PAGE 0x0803F800u
#define PIN(n, mode) ((uint32_t)(mode) << (4 * ((n) % 8)))
enum { ANALOG = 0x0, OUT_PP = 0x2, OUT_OD = 0x7, IN_PULL = 0x8, AF_PP = 0xB };

void irq_off(void) { __asm volatile("cpsid i" ::: "memory"); }
void irq_on(void) { __asm volatile("cpsie i" ::: "memory"); }
uint32_t board_cycles(void) { return DWT_CYCCNT; }

static bool watchdog_reset;
bool board_watchdog_reset(void) { return watchdog_reset; }

void delay_us(uint32_t us)
{
    uint32_t t0 = DWT_CYCCNT;
    while (DWT_CYCCNT - t0 < us * (CPU_HZ / 1000000u)) {}
}

static void clock_init(void)
{
    /* Back to the internal oscillator first: the bootloader may have left the PLL on. */
    RCC_CR |= 1;
    while (!(RCC_CR & 2)) {}
    RCC_CFGR = 0;
    while (RCC_CFGR & 0xC) {}
    RCC_CR &= ~(1u << 24);
    while (RCC_CR & (1u << 25)) {}
    RCC_CIR = 0;
    RCC_CR |= 1u << 16; /* 8 MHz crystal */
    while (!(RCC_CR & (1u << 17))) {}
    FLASH_ACR = 0x12; /* two wait states, prefetch */
    /* PLL = crystal x 9 = 72 MHz, APB1 = 36 MHz, ADC = 12 MHz */
    RCC_CFGR = (7u << 18) | (1u << 16) | (2u << 14) | (4u << 8);
    RCC_CR |= 1u << 24;
    while (!(RCC_CR & (1u << 25))) {}
    RCC_CFGR |= 2;
    while ((RCC_CFGR & 0xC) != 8) {}
}

void motors_kill(void)
{
    GPIOC->BRR = 0xFu << 6;
    GPIOC->CRL = (GPIOC->CRL & 0x00FFFFFFu) | PIN(6, OUT_PP) | PIN(7, OUT_PP);
    GPIOC->CRH = (GPIOC->CRH & 0xFFFFFF00u) | PIN(8, OUT_PP) | PIN(9, OUT_PP);
}

static void motors_connect(void)
{
    GPIOC->CRL = (GPIOC->CRL & 0x00FFFFFFu) | PIN(6, AF_PP) | PIN(7, AF_PP);
    GPIOC->CRH = (GPIOC->CRH & 0xFFFFFF00u) | PIN(8, AF_PP) | PIN(9, AF_PP);
}

/* Slow decay: the driving input stays high and the other is high for the "off" part of
 * the period (both high = brake).  The mean terminal voltage is then duty x battery,
 * which is what the motor model assumes.  Yahboom's own code uses fast decay. */
static void bridge(volatile uint32_t *drive, volatile uint32_t *other, float duty)
{
    if (duty < 0) {
        volatile uint32_t *t = drive;
        drive = other;
        other = t;
        duty = -duty;
    }
    if (duty > 0.98f)
        duty = 0.98f;
    *drive = PWM_TOP;
    *other = PWM_TOP - (uint32_t)(duty * PWM_TOP);
}

void motors_set(float vl, float vr, float vbat)
{
    if (!(vbat > 6.0f))
        vbat = 6.0f;
    /* The motors are mounted mirrored: left drives forward on IN2, right on IN1. */
    bridge(&TIM8->CCR2, &TIM8->CCR1, vl / vbat);
    bridge(&TIM8->CCR3, &TIM8->CCR4, vr / vbat);
    motors_connect();
}

static void encoder_timer(tim_t *t)
{
    t->ARR = 0xFFFF;
    t->CCMR1 = 0xA1A1; /* both inputs, digital filter 10 as in Yahboom's code */
    t->SMCR = 3;       /* count every edge */
    t->CR1 = 1;
}

void encoders_read(int32_t *left, int32_t *right)
{
    static uint16_t pl, pr;
    static int32_t l, r;
    uint16_t cl = (uint16_t)TIM3->CNT, cr = (uint16_t)TIM4->CNT;
    l += (int16_t)(uint16_t)(cl - pl);
    r -= (int16_t)(uint16_t)(cr - pr);
    pl = cl;
    pr = cr;
    *left = l;
    *right = r;
}

void board_init(void)
{
    watchdog_reset = RCC_CSR & (1u << 29);
    RCC_CSR |= 1u << 24;
    clock_init();
    DEMCR |= 1u << 24;
    DWT_CYCCNT = 0;
    DWT_CTRL |= 1;
    DBGMCU_CR |= 1u << 8; /* watchdog stops while a debugger halts the core */

    RCC_AHBENR |= 1;                                                     /* DMA1 */
    RCC_APB2ENR |= 1 | (0xFu << 2) | (1u << 9) | (1u << 13) | (1u << 14);  /* AFIO, GPIOA-D, ADC1, TIM8, USART1 */
    RCC_APB1ENR |= (1u << 1) | (1u << 2) | (1u << 4) | (1u << 20);       /* TIM3, TIM4, TIM6, UART5 */
    motors_kill();
    AFIO_MAPR = 2u << 24; /* SWD stays, JTAG off: frees PB3 for the LED */

    GPIOA->ODR = (1u << 6) | (1u << 7) | (1u << 8) | (1u << 10);
    GPIOA->CRL = (GPIOA->CRL & 0x000FFFFFu) | PIN(5, ANALOG) | PIN(6, IN_PULL) | PIN(7, IN_PULL);
    GPIOA->CRH = (GPIOA->CRH & 0xFFFF0000u) | PIN(8, IN_PULL) | PIN(9, AF_PP) | PIN(10, IN_PULL) | PIN(11, OUT_PP);
    GPIOB->ODR = (1u << 6) | (1u << 7) | SCL | SDA | (0xFu << 12);
    GPIOB->CRL = (GPIOB->CRL & 0x00FF0FFFu) | PIN(3, OUT_PP) | PIN(6, IN_PULL) | PIN(7, IN_PULL);
    GPIOB->CRH = (GPIOB->CRH & 0x000000FFu) | PIN(10, OUT_OD) | PIN(11, OUT_OD) | PIN(12, OUT_PP) | PIN(13, OUT_PP) |
                 PIN(14, IN_PULL) | PIN(15, OUT_PP);

    GPIOC->CRH = (GPIOC->CRH & 0xFFF0FFFFu) | PIN(12, AF_PP);
    GPIOD->ODR = 1u << 2;
    GPIOD->CRL = (GPIOD->CRL & 0xFFFFF0FFu) | PIN(2, IN_PULL);
    UART5->BRR = CPU_HZ / 2 / 9600;
    UART5->CR1 = (1u << 13) | (1u << 5) | (1u << 3) | (1u << 2); /* on, RX interrupt, TX, RX */
    NVIC_IPR(IRQ_UART5) = 0x10; /* above the control tick: a byte takes 1 ms, a step up to 3 ms */
    NVIC_ISER(IRQ_UART5 / 32) = 1u << (IRQ_UART5 % 32);

    TIM8->PSC = 0;
    TIM8->ARR = PWM_TOP - 1;
    TIM8->CCMR1 = 0x6868; /* PWM mode 1, preload */
    TIM8->CCMR2 = 0x6868;
    TIM8->CCER = 0x1111;
    TIM8->BDTR = 1u << 15;
    TIM8->EGR = 1;
    TIM8->CR1 = 0x81;

    encoder_timer(TIM3);
    encoder_timer(TIM4);

    ADC1->SMPR2 = 7u << 15; /* channel 5, 239.5 cycles */
    ADC1->SQR3 = 5;
    ADC1->CR2 = 3; /* on, continuous */
    delay_us(10);
    ADC1->CR2 |= 1u << 3;
    while (ADC1->CR2 & (1u << 3)) {}
    ADC1->CR2 |= 1u << 2;
    while (ADC1->CR2 & (1u << 2)) {}
    ADC1->CR2 |= 1; /* start */
}

void board_start_tick(uint32_t hz)
{
    TIM6->PSC = 71; /* 1 MHz */
    TIM6->ARR = 1000000u / hz - 1;
    TIM6->EGR = 1;
    TIM6->SR = 0;
    TIM6->DIER = 1;
    NVIC_IPR(IRQ_TIM6) = 0x40;
    NVIC_ISER(IRQ_TIM6 / 32) = 1u << (IRQ_TIM6 % 32);
    TIM6->CR1 = 1;
}

void TIM6_IRQHandler(void)
{
    TIM6->SR = 0;
    app_tick();
    watchdog_feed();
}

bool board_tick_late(void) { return TIM6->SR & 1; }

void watchdog_start(void)
{
    IWDG_KR = 0xCCCC;
    IWDG_KR = 0x5555;
    IWDG_PR = 2; /* 40 kHz / 16 */
    IWDG_RLR = 625;
    while (IWDG_SR) {}
    IWDG_KR = 0xAAAA;
}

void watchdog_feed(void) { IWDG_KR = 0xAAAA; }

float battery_volts(void) { return (float)(ADC1->DR & 0xFFF) * (3.3f / 4096.0f * 4.03f); }
bool key_down(void) { return !(GPIOA->IDR & (1u << 8)); }
void led(bool on) { GPIOB->BSRR = on ? 1u << 3 : 1u << 19; }
void buzzer(bool on) { GPIOA->BSRR = on ? 1u << 11 : 1u << 27; }

/* ------------------------------------------------------------------ MPU6050 on bit-banged I2C */

#define MPU 0x68

static void wait_cycles(uint32_t n)
{
    uint32_t t0 = DWT_CYCCNT;
    while (DWT_CYCCNT - t0 < n) {}
}

static void scl(bool high)
{
    if (high) {
        GPIOB->BSRR = SCL;
        wait_cycles(50); /* 0.7 us high, 1.3 us low: 400 kHz fast mode */
    } else {
        GPIOB->BRR = SCL;
        wait_cycles(45);
    }
}

static void sda(bool high)
{
    if (high)
        GPIOB->BSRR = SDA;
    else
        GPIOB->BRR = SDA;
    wait_cycles(45);
}

static void i2c_start(void) { sda(1); scl(1); sda(0); scl(0); }
static void i2c_stop(void) { sda(0); scl(1); sda(1); }

static bool i2c_write(uint8_t b)
{
    for (int i = 7; i >= 0; i--) {
        sda((b >> i) & 1);
        scl(1);
        scl(0);
    }
    sda(1);
    scl(1);
    bool ack = !(GPIOB->IDR & SDA);
    scl(0);
    return ack;
}

static uint8_t i2c_read(bool ack)
{
    uint8_t b = 0;
    sda(1);
    for (int i = 0; i < 8; i++) {
        scl(1);
        b = (uint8_t)((b << 1) | !!(GPIOB->IDR & SDA));
        scl(0);
        wait_cycles(45);
    }
    sda(!ack);
    scl(1);
    scl(0);
    return b;
}

static bool mpu_write(uint8_t reg, uint8_t v)
{
    i2c_start();
    bool ok = i2c_write(MPU << 1) && i2c_write(reg) && i2c_write(v);
    i2c_stop();
    return ok;
}

static bool mpu_read(uint8_t reg, uint8_t *buf, int n)
{
    i2c_start();
    if (!(i2c_write(MPU << 1) && i2c_write(reg))) {
        i2c_stop();
        return false;
    }
    i2c_start();
    if (!i2c_write(MPU << 1 | 1)) {
        i2c_stop();
        return false;
    }
    for (int i = 0; i < n; i++)
        buf[i] = i2c_read(i < n - 1);
    i2c_stop();
    return true;
}

bool imu_init(uint8_t *who)
{
    *who = 0;
    for (int i = 0; i < 9; i++) { /* free a bus left mid-transfer by a reset */
        scl(0);
        scl(1);
    }
    i2c_stop();
    if (!mpu_read(0x75, who, 1) || *who == 0x00 || *who == 0xFF)
        return false;
    mpu_write(0x6B, 0x80); /* reset */
    delay_us(100000);
    bool ok = mpu_write(0x6B, 0x01); /* wake, clock from the gyro */
    delay_us(10000);
    ok = ok && mpu_write(0x19, 0);    /* 1 kHz sampling */
    ok = ok && mpu_write(0x1A, 2);    /* 94 Hz low-pass */
    ok = ok && mpu_write(0x1B, 0x08); /* +-500 deg/s, 65.5 LSB per deg/s */
    ok = ok && mpu_write(0x1C, 0x00); /* +-2 g, 16384 LSB per g */
    ok = ok && mpu_read(0x75, who, 1); /* again: the first read after a reset can come out shifted */
    if (*who == 0x70 || *who == 0x71 || *who == 0x73)
        mpu_write(0x1D, 2); /* the later MPU-65xx family filters the accelerometer here */
    delay_us(50000);
    return ok;
}

bool imu_read(imu_raw_t *r)
{
    uint8_t b[14];
    if (!mpu_read(0x3B, b, 14))
        return false;
    r->ax = (int16_t)(b[0] << 8 | b[1]);
    r->ay = (int16_t)(b[2] << 8 | b[3]);
    r->az = (int16_t)(b[4] << 8 | b[5]);
    r->gx = (int16_t)(b[8] << 8 | b[9]);
    r->gy = (int16_t)(b[10] << 8 | b[11]);
    r->gz = (int16_t)(b[12] << 8 | b[13]);
    return true;
}

/* ------------------------------------------------------------------ PS2 receiver */

/* Bit-banged at 100 kHz.  The tick interrupt may stretch a clock phase. */
void pad_transfer(const uint8_t *tx, uint8_t *rx, int n)
{
    GPIOB->BRR = 1u << 12;
    delay_us(16);
    for (int i = 0; i < n; i++) {
        rx[i] = 0;
        for (int bit = 0; bit < 8; bit++) {
            GPIOB->BSRR = tx[i] >> bit & 1 ? 1u << 15 : 1u << 31;
            GPIOB->BRR = 1u << 13;
            delay_us(5);
            if (GPIOB->IDR & (1u << 14)) rx[i] |= (uint8_t)(1u << bit);
            GPIOB->BSRR = 1u << 13;
            delay_us(5);
        }
        delay_us(16);
    }
    GPIOB->BSRR = 1u << 12;
}

/* ------------------------------------------------------------------ Bluetooth module */

static uint8_t bt_rx[128], bt_tx[128];
static volatile uint32_t bt_rx_head, bt_rx_tail, bt_tx_head, bt_tx_tail;

void UART5_IRQHandler(void)
{
    uint32_t sr = UART5->SR;
    if (sr & 0x2F) { /* data or an error: reading DR clears both */
        uint8_t c = (uint8_t)UART5->DR;
        if ((sr & (1u << 5)) && bt_rx_head - bt_rx_tail < sizeof bt_rx)
            bt_rx[bt_rx_head++ % sizeof bt_rx] = c;
    }
    if (UART5->CR1 & (1u << 7) && sr & (1u << 7)) {
        if (bt_tx_tail != bt_tx_head)
            UART5->DR = bt_tx[bt_tx_tail++ % sizeof bt_tx];
        else
            UART5->CR1 &= ~(1u << 7);
    }
}

int phone_getc(void)
{
    if (bt_rx_tail == bt_rx_head) return -1;
    int c = bt_rx[bt_rx_tail % sizeof bt_rx];
    bt_rx_tail++;
    return c;
}

void phone_write(const char *s, unsigned n)
{
    if (sizeof bt_tx - (bt_tx_head - bt_tx_tail) < n) return;
    for (unsigned i = 0; i < n; i++) bt_tx[(bt_tx_head + i) % sizeof bt_tx] = (uint8_t)s[i];
    irq_off();
    bt_tx_head += n;
    UART5->CR1 |= 1u << 7;
    irq_on();
}

/* ------------------------------------------------------------------ settings in flash */

const uint32_t *flash_saved(void) { return (const uint32_t *)SAVE_PAGE; }

static bool flash_wait(void)
{
    while (FLASH_SR & 1) {}
    bool ok = !(FLASH_SR & 0x14);
    FLASH_SR = 0x34;
    return ok;
}

bool flash_save(const uint32_t *w, uint32_t n)
{
    FLASH_KEYR = 0x45670123;
    FLASH_KEYR = 0xCDEF89AB;
    FLASH_CR = 2;
    FLASH_AR = SAVE_PAGE;
    FLASH_CR = 2 | (1u << 6);
    bool ok = flash_wait();
    FLASH_CR = 1;
    volatile uint16_t *p = (volatile uint16_t *)SAVE_PAGE;
    for (uint32_t i = 0; i < n && ok; i++) {
        *p++ = (uint16_t)w[i];
        ok = flash_wait();
        *p++ = (uint16_t)(w[i] >> 16);
        ok = flash_wait() && ok;
    }
    FLASH_CR = 1u << 7; /* lock */
    for (uint32_t i = 0; i < n; i++)
        ok = ok && flash_saved()[i] == w[i];
    return ok;
}
