/* Framed serial link on USART1: telemetry out, text commands in.
 *
 * Frame: A5 5A type length payload CRC16(type..payload), little endian,
 * CRC-16/CCITT-FALSE.  Commands are plain text lines. */
#ifndef LINK_UART_H
#define LINK_UART_H

#include <stdbool.h>
#include <stdint.h>

#define LINK_BAUD 460800u
enum { FRAME_TELEMETRY = 1, FRAME_TEXT = 2, FRAME_CAPTURE = 3 };

void link_init(void);
/* Queues a whole frame or none of it. Callable from the control interrupt and from main. */
bool link_send(uint8_t type, const void *payload, uint8_t len);
uint32_t link_dropped(void);
/* Next complete command line, or 0. */
char *link_line(void);

#endif
