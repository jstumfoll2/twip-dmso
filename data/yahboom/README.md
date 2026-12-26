# Recordings from the Yahboom robot

Taken on 25 December 2026 with the firmware on branch `claude/project-thread-0isylv`.

| File | What |
|---|---|
| `motor_left_2026-12-25.csv`, `motor_right_2026-12-25.csv` | `robot.py motor left/right --out`: speed steps at ±3, ±4.5, ±6 V, robot upside down, battery 12.5 V. Firmware design 8d36596a. |
| `balance_2026-12-25_1.csv` | `robot.py dump` after the first balance (LQR on the complementary filter, dz 0.3, trim 0, design 45e6ea38): the last 7.5 s of a 43.1 s run on a table, stopped by the user. |
| `balance_2026-12-25_1_status.txt` | `status` right after that run. |
| `balance_2026-12-25_1_replay.txt` | `robot.py replay` on it: the DMSO offline and Corollary 3.2. |
| `balance_2026-12-25_1_summary.txt` | Tilt from the complementary filter, position from the encoders, motor voltage: RMS, peak-to-peak and dominant frequencies. |
| `phone_drive_fast_2026-12-25.csv` | `robot.py dump` after driving from the phone app on Fast (firmware 9b793ed, design 45e6ea38, dz 0.2): the last 7.5 s, reversing, a jolt at 0.45 s, about 4 s forward at full stick, stop; stopped by the user. The capture has no commanded-speed column. |
| `drive_2026-12-25_1_status.txt` | `status` right after that drive. |
| `phone_drive_fast_2026-12-25_summary.txt` | Speed, tilt, motor voltage and buzz, and the commanded speed recovered by rerunning the C core on the recording. |

Motor test results, left / right: ke 0.332 / 0.352 V s/rad, running friction 0.48 / 0.34 V,
breakaway 0.54-0.57 / 0.61-0.85 V, time constant 76 / 58 ms.
