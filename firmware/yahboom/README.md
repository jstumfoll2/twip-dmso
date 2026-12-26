# Firmware for the Yahboom SBR-STM32

Runs the thesis filters, observer and controllers on the kit's STM32F103RCT6 at 200 Hz.
First-time setup, step by step: [`docs/yahboom/SETUP.md`](../../docs/yahboom/SETUP.md).

**Partly checked on the real board.** On 25 December 2026, on starforge's robot with the battery
switch off: the USB reset sequence in the Makefile (`make id`, `backup` and `flash` all worked), start-up,
the MPU6050 bus (WHO_AM_I 0x68, no errors), gyro calibration (2.2 s), the serial link (200 frames
a second, none lost) and the idle loop time (667 us worst of 5000). **Not yet checked on the board:**
motor outputs, encoder inputs, sign conventions, KEY1, the battery reading against a meter, and
anything with the motors live. Before that, the C core was checked against the Python
implementation, the state machine and safety stops against a simulated robot
(`tests/test_yahboom_*.py`), and the image booted on an emulated STM32F103.

The ultrasonic sensor (PA0/PA1), OLED (PB8/PB9) and Bluetooth module (UART5, PC12/PD2) can stay
fitted: this firmware leaves their pins as inputs and does not use them.

| Path | |
|---|---|
| `robot.json` | your robot's parameters |
| `core/` | filters, DMSO, LQR, backstepping: portable C, no hardware access |
| `core/design.c` | generated constants; run `scripts/gen_yahboom_firmware.py` after editing `robot.json` |
| `target/app.c` | states, limits, commands, telemetry |
| `target/board.c`, `link_uart.c`, `startup.c` | registers, IMU bus, serial link |
| `host/` | builds of the same code for a PC, used by the tests |

## States

The motors are off after every reset. KEY1 starts arming: hold the robot within 4° of
upright and still for half a second and it beeps and balances. KEY1 again, or `stop`, turns
the motors off. LED: fast blink = calibrating, slow = idle, medium = arming, steady = motors live.

It turns the motors off by itself when the tilt passes 35°, the speed 1.2 m/s, the
distance 1.5 m, the battery drops under 9.6 V (it will not arm under 10.5 V), the IMU fails
three times in a row, the control loop runs late, or the program hangs.

## Commands

Text lines at 460800 baud, easiest through `scripts/robot.py console`.

| Command | |
|---|---|
| `status` | state, battery, loop time, settings |
| `stop` | motors off |
| `set NAME VALUE` | see below; only while idle, except `vdes`, `turn` and `trim` |
| `zero` | the robot is being held at its balance point: make that tilt zero |
| `autotrim` | use the mean tilt of the last run as zero |
| `save`, `defaults` | store the settings in flash; go back to the design values |
| `cal` | repeat the gyro calibration |
| `test l\|r\|b VOLTS SECONDS` | run motors, up to 8 V and 10 s; wheels off the ground |
| `ramp l\|r` | find the breakaway voltage; wheels off the ground |
| `dump` | send the on-board recording of the last run (last 7.5 s; `capdiv 4` gives 30 s) |
| `stream on\|off` | telemetry |
| `pad` | what the PS2 controller is sending |

| Setting | |
|---|---|
| `est` | 0 complementary filter, 1 Kalman filter |
| `fb` | controller uses 0 the filter output, 1 the DMSO state |
| `ctl` | 0 LQR, 1 backstepping, 2 backstepping with networks |
| `k1`..`k4`, `ky1`, `ky2` | LQR gains (V per m, m/s, rad, rad/s) and yaw gains |
| `trim` | rad, tilt offset |
| `dz`, `vmax` | V, deadzone compensation and command limit |
| `drag` | V that rolling resistance takes while driving, added to the LQR feedforward with the matching lean; 0 by default. 0.29 fits the drive recorded on 2026-12-25; use it with `vmax 10` |
| `vdes` | m/s, forward speed, up to 0.5 |
| `turn` | rad/s, turn rate, left positive, up to 2 |
| `up` | 1 = KEY1 also stands the robot up from its stabilizers; 0 after a reset unless saved |
| `pad` | 1 = the PS2 controller drives the robot; 0 after a reset unless saved |
| `phone` | 1 = the phone app drives the robot; 0 after a reset unless saved |

The DMSO always runs, so its estimates are in the logs even while `fb` is 0.

## Standing up by itself

With `set up 1`, press KEY1 while the robot rests still on its stabilizers (a lean of 10 to 34°).
It beeps for 1.5 s, during which KEY1 cancels, then the controller stands it up: it drives about
40 cm toward the side it leans to and comes back. Use the floor, with a clear meter in front.

## Phone

`set phone 1` listens on the Bluetooth module (UART5, 9600 baud) for the app in `../../android`.
Protocol: `target/phone.h`. A drive command older than 0.5 s counts as centered sticks.

## Hitting something

While the PS2 controller or the phone is on, a robot that is blocked (it stays far slower than the
command, or it leans without falling) backs off for 1.5 s. It then ignores the stick in that direction
until the stick has been released. While driving, the position reference stays within 0.5 m of the robot.

## PS2 controller

The receiver plugs into the PS2 connector (PB12 to PB15). Its wiring and protocol follow
Yahboom's course. `set pad 1` turns it on, `save` keeps it.

| Control | |
|---|---|
| left stick or arrows, up and down | drive, up to 0.25 m/s |
| right stick or arrows, left and right | turn, up to 1.5 rad/s |
| R1 held | drive up to 0.5 m/s |
| START | the same as KEY1 when idle: hold the robot upright and still |
| SELECT | motors off. The robot falls: hold it first |

The sticks set the speed reference (`vdes`, `turn`) of whichever controller is selected with
`ctl`, ramped at 0.5 m/s². With the sticks centered the robot holds its place. If the readings
stop for 0.2 s it slows down and stands still, still balancing.

## Loop time

Counted in Cortex-M3 instructions, one control step takes about 14,000 for LQR with the
DMSO and 150,000 with the networks, out of 360,000 clock cycles per loop. `status` shows
the measured worst case. If the networks come close to 5000 us, stay with `ctl 1`.
