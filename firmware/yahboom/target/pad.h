/* PS2 wireless controller: its receiver is read by the main loop, 50 times a second. */
#ifndef PAD_H
#define PAD_H

#include <stdbool.h>
#include <stdint.h>

enum { /* bits of pad_t.buttons, 1 = pressed */
    PAD_SELECT = 1 << 0, PAD_START = 1 << 3,
    PAD_UP = 1 << 4, PAD_RIGHT = 1 << 5, PAD_DOWN = 1 << 6, PAD_LEFT = 1 << 7,
    PAD_L1 = 1 << 10, PAD_R1 = 1 << 11,
};

typedef struct {
    bool ok;          /* a good reading with sticks within the last 0.2 s */
    uint8_t id;       /* last mode byte: 0x73 sticks, 0x41 buttons only, 0xFF or 0x00 nothing there */
    uint16_t buttons;
    uint16_t pressed; /* buttons that went down with this reading */
    uint8_t rx, ry, lx, ly; /* 0..255, left and up are 0 */
    uint32_t good, bad; /* readings with and without stick data, since reset */
} pad_t;

/* One exchange with the receiver, about 1 ms. */
void pad_poll(pad_t *p);

/* What the sticks ask for: forward m/s and turn rad/s (left positive).  R1 doubles the speed. */
void pad_drive(const pad_t *p, float *v, float *turn);

#endif
