/* Yahboom SBR-STM32 expansion board (schematic YB-EST01-V2.0).
 *
 *   PC6 PC7   left motor  IN1 IN2 (AT8236), TIM8 CH1 CH2
 *   PC8 PC9   right motor IN1 IN2 (AT8236), TIM8 CH3 CH4
 *   PA6 PA7   left encoder,  TIM3        PB6 PB7  right encoder, TIM4
 *   PB11 PB10 MPU6050 SCL SDA: swapped with respect to the I2C2 peripheral, so bit-banged
 *   PA9 PA10  USART1 to the CH340 (USB-C)
 *   PB12 PB13 PB14 PB15  PS2 receiver: select, clock, data in, command out
 *   PC12 PD2  UART5 to the Bluetooth module: out, in
 *   PA5       battery / 4.03             PB3  LED (high = on)
 *   PA8       KEY1 (low = pressed)       PA11 buzzer (high = on)
 */
#ifndef BOARD_H
#define BOARD_H

#include <stdbool.h>
#include <stdint.h>

#define CPU_HZ 72000000u

typedef struct { int16_t ax, ay, az, gx, gy, gz; } imu_raw_t;

void board_init(void);          /* clocks, pins, motors off, cycle counter */
void board_start_tick(uint32_t hz); /* calls app_tick() from the timer interrupt */
bool board_tick_late(void);     /* the next tick is already due */
bool board_watchdog_reset(void); /* the last reset came from the watchdog */
uint32_t board_cycles(void);    /* free-running CPU cycle counter */
void irq_off(void);
void irq_on(void);
void watchdog_start(void);      /* about 0.25 s */
void watchdog_feed(void);
void delay_us(uint32_t us);

void motors_kill(void);         /* pins low: both bridges coast. Safe from any context */
void motors_set(float vl, float vr, float vbat); /* volts, forward positive */

void encoders_read(int32_t *left, int32_t *right); /* running counts, forward positive */
bool imu_init(uint8_t *who_am_i);
bool imu_read(imu_raw_t *r);
float battery_volts(void);
bool key_down(void);
/* Exchange n bytes with the PS2 receiver, least significant bit first. */
void pad_transfer(const uint8_t *tx, uint8_t *rx, int n);
int phone_getc(void); /* next byte from the Bluetooth module, or -1 */
void phone_write(const char *s, unsigned n); /* all of it or, if the buffer is full, nothing */
void led(bool on);
void buzzer(bool on);

/* Last flash page. */
bool flash_save(const uint32_t *words, uint32_t n);
const uint32_t *flash_saved(void);

#endif
