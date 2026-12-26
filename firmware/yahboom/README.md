# Firmware for the Yahboom SBR-STM32

Runs the thesis filters, observer and controllers on the kit's STM32F103RCT6 at 200 Hz.
First-time setup, step by step: [`docs/yahboom/SETUP.md`](../../docs/yahboom/SETUP.md).

**Not yet run on the real board.** What was checked: the C core against the Python
implementation, the state machine and safety stops against a simulated robot
(`tests/test_yahboom_*.py`), and the start-up, IMU bus and serial link by booting the image on
an emulated STM32F103. Motor outputs, encoder inputs and the USB reset circuit follow the
schematic and Yahboom's code but need the bench checks in the guide.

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
| `set NAME VALUE` | see below; only while idle, except `vdes` and `trim` |
| `zero` | the robot is being held at its balance point: make that tilt zero |
| `autotrim` | use the mean tilt of the last run as zero |
| `save`, `defaults` | store the settings in flash; go back to the design values |
| `cal` | repeat the gyro calibration |
| `test l\|r\|b VOLTS SECONDS` | run motors, up to 8 V and 10 s; wheels off the ground |
| `ramp l\|r` | find the breakaway voltage; wheels off the ground |
| `dump` | send the on-board recording of the last run (last 7.5 s; `capdiv 4` gives 30 s) |
| `stream on\|off` | telemetry |

| Setting | |
|---|---|
| `est` | 0 complementary filter, 1 Kalman filter |
| `fb` | controller uses 0 the filter output, 1 the DMSO state |
| `ctl` | 0 LQR, 1 backstepping, 2 backstepping with networks |
| `k1`..`k4`, `ky1`, `ky2` | LQR gains (V per m, m/s, rad, rad/s) and yaw gains |
| `trim` | rad, tilt offset |
| `dz`, `vmax` | V, deadzone compensation and command limit |
| `vdes` | m/s, forward speed, up to 0.5 |

The DMSO always runs, so its estimates are in the logs even while `fb` is 0.

## Loop time

Counted in Cortex-M3 instructions, one control step takes about 14,000 for LQR with the
DMSO and 150,000 with the networks, out of 360,000 clock cycles per loop. `status` shows
the measured worst case. If the networks come close to 5000 us, stay with `ctl 1`.
