/* The application: state machine, safety limits, commands. All hardware access goes
 * through board.h and link_uart.h, so host/fake_board.c can replace the robot. */
#ifndef APP_H
#define APP_H

void app_init(void);
void app_poll(void); /* main loop body */
void app_tick(void); /* 200 Hz control step */

#endif
