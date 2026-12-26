# Yahboom's plant model against ours

Every number here comes from `uv run python scripts/compare_yahboom_model.py`. Yahboom's
side is `parameter_LQR.m` and the STM32 code of its LQR course. None of it has been
checked on the robot yet.

## Result

**The mechanical equations are the same.** With torque as the input, Yahboom's `A` and `B`
equal ours to 12 digits once its tilt sign is flipped (Yahboom's tilt is positive forward,
ours is positive backward). Yahboom's model gives back the gains compiled into its
firmware, so this is the model it really uses.

| Coefficient | Yahboom | Ours (M1) | Reversed reaction sign (M2) |
|---|---|---|---|
| x acceleration per rad of tilt | 14.143 | 14.143 | 14.143 |
| tilt acceleration per rad of tilt | 410.97 | 410.97 | 410.97 |
| x acceleration per N m on each wheel | 221.55 | 221.55 | 59.48 |
| tilt acceleration per N m on each wheel | 4766.5 | 4766.5 | 57.1 |

This also bears on the thesis. Yahboom derived its equations independently, and they have
the same motor reaction sign as the corrected thesis model. The reversed sign is off by a
factor of 80 in the last row.

## Where the models differ

| | Yahboom | Ours |
|---|---|---|
| Input | wheel acceleration, assumed to follow the command | motor voltage |
| Motor resistance and back-EMF | left out | included |
| Rotor inertia through the gearbox | left out | added for this robot (`Jr`) |
| Body inertia about the CG | 7.1e-4 kg m² | 1.48e-3 kg m² |
| Yaw | included | separate small loop in the firmware |

- **Body inertia.** Yahboom's slab formula uses *half* the base plate length (57.5 mm)
  where the formula needs the full length. With 115 mm the inertia doubles.
- **Rotor inertia.** The rotor turns 30 times faster than the wheel, so its inertia counts
  900 times. Our estimate of 6e-4 kg m² per motor (nobody publishes it) is about as large
  as the inertia of the whole robot seen at the wheels. It cuts the response to a volt by
  a factor of five, so it is the first thing to measure. Too high a guess is the safe side.

| Model | Unstable pole | x acceleration per V | tilt acceleration per V |
|---|---|---|---|
| Yahboom, torque input | 20.3 /s | | |
| + resistance and back-EMF | 9.1 /s | 8.7 | 187 |
| + full-length inertia | 8.3 /s | 5.6 | 98 |
| + rotor inertia (design model) | 8.0 /s | 1.1 | 19 |
| thesis robot | 6.0 /s | 1.9 | 11.7 |

The kit falls about a third faster than the thesis robot, which is why the firmware runs
at 5 ms instead of 10 ms.

## The two controllers

Yahboom's code turns its commanded acceleration into PWM as `2400 (speed + accel x 5 ms)`.
At 12 V that is a voltage law, `V = -K [x, xdot, tilt, tilt rate]`:

| | x | xdot | tilt | tilt rate |
|---|---|---|---|---|
| Yahboom | -3.1 | -13.7 | 18.1 | 1.80 |
| Ours | -1.9 | -19.7 | 21.0 | 1.96 |

Two unrelated designs land close together. The 2400 counts per m/s are about the
motor's back-EMF (10 V per m/s at 12 V, against 9.7 from the listing), so Yahboom's code
makes up for the back-EMF its model leaves out.

Yahboom adds 5.4 V to every nonzero command to get past the deadzone. It drives the motors in fast-decay
mode, where low duty cycles produce little torque. Our firmware uses slow decay, where the
average voltage is duty times battery voltage, so it should need far less.

Smaller things in Yahboom's code: `x` is computed with 1560 counts per turn, but the
encoder gives 1320, so `x` reads 15% short; the encoder reading is not corrected for body
tilt; and the yaw-rate gain is 15.8 where its own design gives 3.95.

## Simulation of the firmware

The robot's C code, compiled for a PC, balancing 48 simulated robots (rotor inertia 1 to
12e-4, motor strength 0.7 to 1.3, CG height 0.8 to 1.3, deadzone 0 or 0.5 V):

| Mode | Still balancing after 8 s | Median RMS tilt |
|---|---|---|
| LQR | 48 of 48 | 0.07° |
| LQR on the DMSO state | 48 of 48 | 0.02° |
| Kalman filter + LQR | 48 of 48 | 0.06° |
| backstepping | 44 of 48 | 0.15° |
| backstepping on the DMSO state | 45 of 48 | 0.05° |
| backstepping with networks | 44 of 48 | 0.13° |

The backstepping failures all have twice the assumed rotor inertia and a weak motor. So the
order on the robot is LQR, then the DMSO, then backstepping, with the rotor inertia
measured first.

One limit: with *no* rotor inertia at all, our LQR oscillates at the sample rate in
simulation. A geared motor always has some, and 1e-4 is already enough.

The simulation leaves out gear backlash, wheel slip and flex.
