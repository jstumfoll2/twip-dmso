# Setting up the Yahboom robot from starforge (Rocky Linux 9)

From the box to balancing on our controller. Do the parts in order: each one ends with a
check, and the next part assumes it passed.

The firmware has been tested in simulation and on an emulated chip. On the real board, parts 2 to 4 and step 2 of part 5
have been done (see the [firmware README](../../firmware/yahboom/README.md)); the motors and encoders
have **not yet run** on it. Parts 4 to 6 exist to catch what the simulations cannot see.

## 1. Assemble it and run Yahboom's own program

This shows that the hardware works before anything of ours is on it.

1. Assemble the kit with [Yahboom's video and manual](https://github.com/YahboomTechnology/Self-balancing-robot-car).
   Leave off the lidar, camera and tracking boards if you have them: they change the mass.
2. Charge the battery with the supplied charger, in the round charging socket. Stay nearby while it charges.
   A constant buzzer means the battery is low.
3. Stand the robot up, switch the power on, pick "Standard Mode" and press KEY1.
4. **Check:** it balances. Note which way it drives when the app says forward and put a
   piece of tape on that side. Everything below calls that side the front.

If it does not balance here, stop: it is an assembly or hardware problem, not ours.

## 2. Prepare starforge

```bash
sudo dnf install -y epel-release
sudo dnf install -y git make gcc tar usbutils arm-none-eabi-gcc-cs arm-none-eabi-newlib
sudo dnf install -y stm32flash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

EPEL 9 has no `stm32flash` (checked on starforge, December 2026), so the last line fails there. Build it from
[its download page](https://sourceforge.net/projects/stm32flash/files/) (version 0.7):

```bash
curl -fL -o stm32flash-0.7.tar.gz https://sourceforge.net/projects/stm32flash/files/stm32flash-0.7.tar.gz/download
sha256sum stm32flash-0.7.tar.gz   # c4c9cd8bec79da63b111d15713ef5cc2cd947deca411d35d6e3065e227dc414a
tar xf stm32flash-0.7.tar.gz && cd stm32flash-0.7 && make && sudo make install
```

Give yourself the serial port and a fixed name for the robot:

```bash
sudo usermod -aG dialout $USER
echo 'SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", SYMLINK+="twip", ENV{ID_MM_DEVICE_IGNORE}="1"' | sudo tee /etc/udev/rules.d/60-twip.rules
sudo udevadm control --reload
sudo udevadm trigger --subsystem-match=tty --action=add   # names a robot that is already plugged in
```

Log out and back in so the group applies, or until then put commands that use the port
inside `sg dialout -c '...'`.

Plug the robot's USB-C port into starforge with a **data** cable. The battery switch can stay off.

```bash
lsusb | grep 1a86
ls -l /dev/twip
```

**Check:** `/dev/twip` points to a `ttyUSB` device. If not:

- Nothing from `lsusb`: charge-only cable, or starforge is a virtual machine and needs the USB device passed through.
- `lsusb` shows it but there is no port: run `sudo modprobe ch341`. If the module is missing,
  `sudo dnf install kernel-modules-extra-$(uname -r)`.
- The port appears and disappears: `sudo dnf remove brltty`, a braille driver that claims this USB chip.

## 3. Get the code and build it

```bash
git clone https://github.com/jstumfoll2/twip-dmso.git
cd twip-dmso
git checkout claude/project-thread-0isylv   # until the pull request is merged
uv sync --group robot
uv run --group robot pytest -q
make -C firmware/yahboom
```

**Check:** the tests pass and the build ends with `twip.bin`.

## 4. Copy the factory program, then flash ours

Keep the robot on its side or upside down, battery switch off. USB alone powers the board.
Each of these commands resets the board, so a standing robot would fall.

```bash
cd firmware/yahboom
make id PORT=/dev/twip
```

This only asks the chip who it is. **Check:** it prints a device ID (0x0414 is expected).

```bash
make backup PORT=/dev/twip
ls -l backup/
```

**Check:** `factory.bin` is 262144 bytes, and `options.bin` starts with `a5 5a` (`xxd backup/options.bin`),
which means the chip is not read-protected. `backup/SHA256SUMS` records both. On starforge's robot the
factory program fills the first 65 KiB and its sha256 begins `295292d4`. The backup folder is not in git:
keep a second copy somewhere else. If the chip says it is read-protected, stop and do not
use `stm32flash -k`, which erases it. Yahboom's own copy is `stm32_Balance_Car_L.hex` in the
"Large program" zip of its [download folder](https://drive.google.com/drive/folders/17m8sCOV8bcjjPoRU0qA2wQjn7H7WjvPT).

```bash
make flash PORT=/dev/twip
cd ../..
```

`make restore PORT=/dev/twip` puts the factory program back at any time.

The automatic reset worked on the first try on starforge's robot. If `make id` gets no answer, press RESET
and run it again. If it still fails, the automatic reset does not work on your board. An ST-Link on the 4-pin SWD connector avoids it:
`sudo dnf install openocd`, then `make swd`.

## 5. First start and sign check

1. Press RESET and leave the robot still. The LED blinks fast, the buzzer chirps, then the LED blinks slowly.
   Calibration takes about 2.2 s; it starts over while the robot is moved, so it can take longer.
2. Open the console and type `status`. Leave with Ctrl-C.

   ```bash
   uv run --group robot python scripts/robot.py --port /dev/twip console
   ```

   **Check:** state idle, no IMU errors, no overruns. With the battery switch on, compare
   the battery voltage with a multimeter.
3. Prop the robot so the **wheels are off the ground**, switch the battery on, and run:

   ```bash
   uv run --group robot python scripts/robot.py --port /dev/twip signs
   ```

**Check:** every line says PASS. If one fails, do not go on. Send me the output: a wrong
sign makes the robot drive the wrong way instead of catching itself.

## 6. Measure your robot

The model still uses Yahboom's numbers, some of which are guesses. Write what you measure into
`firmware/yahboom/robot.json`. The first two rows matter most.

| What | How | Field |
|---|---|---|
| Motor speed constant and rotor inertia | wheels off the ground: `robot.py --port /dev/twip motor left`, then `right`; use the average | `motor_ke_Vs_per_rad`, `rotor_inertia_at_wheel_kgm2` |
| Motor resistance | multimeter across an unplugged motor, average over about 10 shaft positions | `motor_R_ohm` |
| Weight | kitchen scale: one wheel, and the robot without wheels, battery in | `mass_wheel_kg`, `mass_body_kg` |
| Wheel radius | roll 5 turns on the floor, distance / 31.4 | `wheel_radius_m` |
| CG height | balance the body without wheels on a pencil edge; distance from the axle | `cg_height_m` |
| Body inertia | hang the body without wheels so it swings front to back, then `robot.py --port /dev/twip swing --mass M --distance D` with D from pivot to CG | `inertia_body_cg_kgm2` |

Put R in first and rebuild before the motor test's inertia value: it uses R and the torque
constant from the file. After editing:

```bash
uv run python scripts/gen_yahboom_firmware.py
make -C firmware/yahboom flash PORT=/dev/twip
```

You can balance with only the motor row done.

## 7. First balance

Clear about 2 m of floor. Keep one hand ready to catch the robot and stay clear of the wheels.

1. In the console, set the friction compensation a little below the running friction that the motor
   test printed. For 0.40 V: `set dz 0.3`.
2. Hold the robot upright where it feels balanced and type `zero`.
3. Press KEY1, keep holding it still, and let go gently when it beeps.
4. It may roll up to half a meter before it settles. Let it stand for 15 seconds.
5. Press KEY1 to stop. Type `autotrim`, then `save`.
6. Run it again. **Check:** it now stays within about 10 cm.

| What you see | Try |
|---|---|
| Buzzes or shakes fast | lower `dz` by 0.1; then `set k4` 20% lower |
| Rocks slowly back and forth | raise `dz` by 0.1 |
| Runs away at once | stop; repeat the sign check |
| Stops with "travel" | repeat `zero` more carefully |

## 8. Record, then add the observer and the new controller

This follows Appendix A of the thesis: watch the observer before letting it steer. To run without
the cable, unplug it, run, plug it back in and fetch the recording:

```bash
uv run --group robot python scripts/robot.py --port /dev/twip dump run1.csv
uv run python scripts/robot.py replay run1.csv
```

**Check:** the DMSO's prediction errors are below "model alone" and Corollary 3.2 is satisfied. Then, one at a time and
each with a recording:

1. `set fb 1`: LQR on the DMSO state.
2. `set ctl 1`: the Chapter 6 backstepping controller. This would be its first run on any
   hardware. In simulation it falls if the rotor inertia is twice the value in `robot.json`, so
   measure that first.
3. `set ctl 2`: the same with the neural networks learning. Check the loop time in `status`.

Put the recordings where I can read them and I will compare them with the simulation.

## 9. Drive it with the PS2 controller

Do this after part 7 works. Plug the receiver into the PS2 connector with the battery off.

1. Switch the controller on. In the console type `pad` with the sticks released, then with the left stick
   pushed up, then with the right stick pushed left. **Check:** "controller ok", then forward 0.25,
   then turn left 1.50. "No stick data": press START to wake the controller, or MODE for the sticks.
2. Hold the left stick up, switch the **controller** off, and type `pad` again after a second.
   **Check:** forward is 0. If it still says 0.25, the receiver repeats its last reading: do not drive
   the robot, and tell me.
3. `set pad 1`, then `save`.
4. Hold the robot upright and still, press START on the controller, and let go when it beeps.
5. Left stick drives, right stick turns, R1 doubles the speed. SELECT cuts the motors, so catch
   the robot first.

## 10. Drive it with a phone or a PS4 controller

The app is in `android/`; every push builds it on GitHub (Actions, "Android app", `balance-robot-app`).
It needs Android 8 or later. The phone talks to the kit's Bluetooth module, and a PS4 controller paired to
the phone drives the robot through the app.

1. In the robot's console: `set phone 1`, `save`. The robot must run firmware with the `phone` setting.
   Unplug USB.
2. Copy `balance-robot.apk` to the phone, open it, and allow the install when Android asks. Open "Balance
   Robot" and allow Nearby devices.
3. Tap Connect and pick the robot. **Check:** the top line says "Ready" and shows the battery voltage.
   If it is not in the list, look in the phone's Bluetooth settings, pair it there (the PIN is usually 1234
   or 0000), and open the list again. To pick another device later, hold Connect.
4. Put the robot on the floor, tap GO and leave the sticks alone until it balances.
   - With `up 0`, hold it upright and still until it beeps.
   - With `up 1`, it can start leaning on its stabilizers: it beeps for 1.5 s, then drives itself up.
     It travels about half a metre, so keep a metre clear.
5. Left stick drives, right stick turns, Slow/Fast changes the speed. STOP cuts the motors, so the robot
   falls onto its stabilizers.
6. PS4 controller: hold SHARE and PS until the light blinks fast, then pair it in the phone's Bluetooth
   settings. Left stick or arrows drive, right stick turns, hold R1 for fast, OPTIONS is GO, SHARE is STOP.

If the phone goes out of range or the app closes, the robot stands still after half a second and keeps
balancing.

If the robot runs into something, it backs off by itself. Let go of the stick before you drive that way again.
