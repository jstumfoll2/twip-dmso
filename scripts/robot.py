"""Talk to the Yahboom robot over USB: console, logs, sign check and Stage 0 measurements.

    uv run --group robot python scripts/robot.py console          # type commands, Ctrl-C to leave
    uv run --group robot python scripts/robot.py log run1.csv -t 20
    uv run --group robot python scripts/robot.py signs            # guided check, wheels off the ground
    uv run --group robot python scripts/robot.py motor left       # speed steps: ke, friction, rotor inertia
    uv run --group robot python scripts/robot.py swing --mass 0.93 --distance 0.08
    uv run --group robot python scripts/robot.py dump run2.csv    # the on-board recording of the last run
    uv run python scripts/robot.py replay run2.csv                # observers offline on a recording
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

from twip.robot_link import (
    BAUD,
    CAPTURE,
    GYRO_DPS_PER_LSB,
    STATES,
    TELEMETRY,
    TEXT,
    CaptureCollector,
    FrameParser,
    fit_step,
    inertia_from_swing,
    motor_constants,
    read_csv,
    swing_period,
    telemetry,
    write_csv,
)
from twip.yahboom import COUNTS_PER_REV

RAD_PER_COUNT = 2 * math.pi / COUNTS_PER_REV


class Robot:
    def __init__(self, port: str):
        import serial

        s = serial.Serial()
        s.port, s.baudrate, s.timeout = port, BAUD, 0.02
        # DTR and RTS drive the board's reset circuit: RTS must stay released, or the
        # RESET button would start the ROM bootloader; DTR stays asserted so that opening
        # the port does not reset a running robot.
        s.dtr, s.rts = True, False
        s.open()
        self.s, self.parser, self.capture = s, FrameParser(), CaptureCollector()
        self.rows: list[dict] = []
        self.text: list[str] = []
        s.reset_input_buffer()

    def poll(self) -> list[tuple[int, bytes]]:
        frames = self.parser.feed(self.s.read(max(1, self.s.in_waiting)))
        for kind, body in frames:
            if kind == TELEMETRY:
                self.rows.append(telemetry(body))
            elif kind == TEXT:
                self.text.append(body.decode(errors="replace"))
            elif kind == CAPTURE:
                self.capture.feed(body)
        return frames

    def run(self, seconds: float) -> list[dict]:
        self.rows = []
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.poll()
        return self.rows

    def send(self, line: str) -> None:
        self.s.write(line.encode() + b"\n")

    def command(self, line: str, timeout: float = 2.0) -> str:
        self.text = []
        self.send(line)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.poll()
            for t in self.text:
                if not t.startswith("state "):
                    if t.startswith("error"):
                        raise SystemExit(f"robot: {t}")
                    return t
        raise SystemExit("no answer from the robot. Is the twip firmware on it, and is the port right?")

    def require_idle(self) -> None:
        rows = self.run(0.5)
        if not rows:
            raise SystemExit("no telemetry. Is the twip firmware on the board? Try the RESET button.")
        if STATES[rows[-1]["state"]] != "idle":
            raise SystemExit(f"the robot is {STATES[rows[-1]['state']]}, not idle")


def show(r: dict) -> str:
    return (f"{STATES[r['state']]:<11} tilt {math.degrees(r['theta']):+7.2f} deg  rate {math.degrees(r['thetadot']):+7.1f} deg/s  "
            f"x {r['x']:+7.3f} m  counts {r['count_left']:+7d} {r['count_right']:+7d}  "
            f"V {r['vl_mv'] / 1000:+6.2f} {r['vr_mv'] / 1000:+6.2f}  battery {r['vbat_mv'] / 1000:5.2f}")


def console(bot: Robot, a) -> None:
    def typed():
        for line in sys.stdin:
            bot.send(line.strip())

    threading.Thread(target=typed, daemon=True).start()
    last = 0.0
    while True:
        bot.poll()
        for t in bot.text:
            print(f"\r\033[K> {t}")
        bot.text = []
        if bot.rows and time.monotonic() - last > 0.1:
            last = time.monotonic()
            print("\r\033[K" + show(bot.rows[-1]), end="", flush=True)
        bot.rows = bot.rows[-1:]


def log(bot: Robot, a) -> None:
    print(f"logging {a.seconds} s, press KEY1 whenever you like")
    rows = bot.run(a.seconds)
    if not rows:
        raise SystemExit("no telemetry received")
    write_csv(a.file, rows)
    lost = rows[-1]["seq"] - rows[0]["seq"] + 1 - len(rows)
    print(f"{len(rows)} samples, {lost} lost -> {a.file}")
    for t in bot.text:
        print(">", t)


def ask(prompt: str) -> None:
    input(f"\n{prompt}\nPress Enter when ready. ")


def signs(bot: Robot, a) -> None:
    bot.require_idle()
    results = []

    def check(name: str, value: float, unit: str, limit: float) -> None:
        ok = value > limit
        results.append(ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {value:+.2f} {unit} (needs more than {limit:+g})")

    print("Forward is the direction the robot drives with Yahboom's program. The key point is that\n"
          "tilt is positive when the body leans BACKWARD and counts go up when it rolls FORWARD.")
    ask("1. Hold the robot upright and still.")
    r0 = bot.run(0.5)[-1]
    ask("2. Lean the body BACKWARD about 20 degrees and hold it there.")
    r1 = bot.run(0.5)[-1]
    check("tilt", math.degrees(r1["theta"] - r0["theta"]), "deg", 8)
    print("   Now lean it forward, then swing it BACKWARD to upright and beyond, during the next 4 s.")
    rows = bot.run(4)
    gyro = np.array([math.degrees(r["thetadot"]) for r in rows])
    slope = np.gradient(np.unwrap([math.atan2(r["ay"], r["az"]) for r in rows]), 0.005)
    slope = np.degrees(np.convolve(slope, np.ones(21) / 21, "same"))
    check("gyro follows accelerometer (correlation)", float(np.corrcoef(gyro, slope)[0, 1]), "", 0.5)
    ask("3. Put it upright on the floor. Then roll it FORWARD about 20 cm while keeping it upright.\n"
        "   You have 5 s after pressing Enter.")
    rows = bot.run(5)
    for side in ("left", "right"):
        d = (rows[-1][f"count_{side}"] - rows[0][f"count_{side}"]) * RAD_PER_COUNT * 0.0336
        check(f"{side} encoder", 100 * d, "cm", 8)
    ask("4. Battery switch ON, wheels OFF THE GROUND, hands clear. Each wheel turns for 1 s.")
    for side in ("left", "right"):
        bot.run(0.2)
        bot.command(f"test {side[0]} 3 1")
        rows = bot.run(1.4)
        moved = {s: (rows[-1][f"count_{s}"] - rows[0][f"count_{s}"]) / COUNTS_PER_REV for s in ("left", "right")}
        other = "right" if side == "left" else "left"
        check(f"{side} motor turns its own wheel forward", moved[side], "turns", 0.3)
        check(f"{other} wheel stays still", -abs(moved[other]), "turns", -0.1)
    if all(results):
        print("\nAll signs are right. Go on to the parameter measurements.")
    else:
        print("\nDo NOT arm the robot: at least one sign is wrong. Send this output to the thread.")
        raise SystemExit(1)


def motor(bot: Robot, a) -> None:
    from twip.firmware import load_robot

    bot.require_idle()
    ask("Battery switch ON, wheels OFF THE GROUND, hands clear.")
    fits, rows_all, t0 = [], [], 0
    for V in (3, -3, 4.5, -4.5, 6, -6):
        bot.command(f"test {a.side[0]} {V} 1.5")
        rows = [r for r in bot.run(2.2) if STATES[r["state"]] == "test" and r["vl_mv"] | r["vr_mv"]]
        if len(rows) < 200:
            raise SystemExit("too few samples during the test")
        rows_all += rows
        t = np.array([r["t_us"] - rows[0]["t_us"] for r in rows]) * 1e-6
        ang = np.array([r[f"count_{a.side}"] - rows[0][f"count_{a.side}"] for r in rows]) * RAD_PER_COUNT
        f = fit_step(t, ang, V)
        fits.append(f)
        print(f"  {V:+5.1f} V: {f.speed:+7.2f} rad/s, time constant {1000 * f.tau:5.1f} ms, battery {rows[-1]['vbat_mv'] / 1000:.2f} V")
        bot.run(0.5)
    p, _ = load_robot()
    m = motor_constants(fits, p.R, p.km, p.Iw)
    print(f"\n  motor_ke_Vs_per_rad          {m['ke']:.4f}   (robot.json has {p.ke})")
    print(f"  rotor_inertia_at_wheel_kgm2  {m['Jr']:.2e} (robot.json has {p.Jr}; uses its R and km)")
    print(f"  running friction             {m['friction_V']:.2f} V")
    print("  breakaway voltage:", end=" ", flush=True)
    bot.text = []
    bot.send(f"ramp {a.side[0]}")
    end = time.monotonic() + 25
    while time.monotonic() < end and not any(t.startswith("breakaway") for t in bot.text):
        bot.poll()
    print(next((t for t in bot.text if t.startswith("breakaway")), "no answer"))
    if a.out:
        write_csv(a.out, rows_all)


def swing(bot: Robot, a) -> None:
    bot.require_idle()
    ask(f"Hang the body so that it swings about a point {a.distance} m above its center of gravity,\n"
        "front to back. Pull it aside about 10 degrees and let go, THEN press Enter and let it swing for 10 s.")
    rows = bot.run(10)
    t = np.array([r["t_us"] - rows[0]["t_us"] for r in rows]) * 1e-6
    T = swing_period(t, np.array([r["gx"] for r in rows]) * math.radians(GYRO_DPS_PER_LSB))
    print(f"  period {T:.4f} s\n  inertia about the CG {inertia_from_swing(T, a.mass, a.distance):.3e} kg m^2")
    print("  Subtract nothing if the wheels were off; otherwise put the body mass and CG without them in robot.json.")


def dump(bot: Robot, a) -> None:
    bot.require_idle()
    bot.send("dump")
    bot.text = []
    end = time.monotonic() + 10
    while time.monotonic() < end and "dump done" not in bot.text:
        bot.poll()
    rows = bot.capture.table()
    if not rows:
        raise SystemExit("nothing recorded yet: the recorder runs while the robot is armed")
    write_csv(a.file, rows)
    print(f"{len(rows)} samples, {rows[-1]['t_us'] / 1e6:.1f} s -> {a.file}")


def replay(_, a) -> None:
    """Appendix A, Stage 1: the DMSO offline on recorded data, and its conditions."""
    from twip.baseline import ComplementaryEstimator
    from twip.control import c2d_zoh
    from twip.dynamics import linear_model
    from twip.firmware import load_robot
    from twip.observers import DMSO
    from twip.sensors import Measurement
    from twip.yahboom import ALPHA

    d = read_csv(a.file)
    p, _ = load_robot()
    if "state" in d:
        keep = d["state"] == STATES.index("armed")
        d = {k: v[keep] for k, v in d.items()}
    t = d["t_us"] * 1e-6
    dt = float(np.median(np.diff(t)))
    gaps = int(np.sum(np.diff(t) > 1.5 * dt))
    if len(t) < 100:
        raise SystemExit("needs at least 100 armed samples")
    pos = np.unwrap((d["count_left"] + d["count_right"]) / 2, period=65536 / 2) * RAD_PER_COUNT * p.r
    tilt = np.arctan2(d["ay"], d["az"])
    # The run's mean tilt is the sensor offset, as in the firmware's "autotrim".
    est = ComplementaryEstimator(ALPHA ** (dt / 0.005), p.r)
    est.initialize([0, 0, tilt[: max(1, int(0.2 / dt))].mean(), 0])
    bias = np.mean(d["gx"]) * GYRO_DPS_PER_LSB
    F, G = c2d_zoh(*linear_model(p), dt)
    obs = DMSO(F, G)
    Y, E, W = [], [], []
    for k in range(len(t)):
        vel = 0.0 if k == 0 else (pos[k] - pos[k - 1]) / dt
        m = Measurement(-math.sin(tilt[k]), math.cos(tilt[k]), d["gx"][k] * GYRO_DPS_PER_LSB - bias, 0, pos[k], vel, dt)
        y = est.update(m, 0.0)
        E.append(np.zeros(4) if obs.xhat is None else y - obs.xhat)
        obs.step(y, d["u_mv"][k] / 1000)
        Y.append(y)
        W.append(np.linalg.norm(obs.W))
    Y, E = np.array(Y), np.array(E)
    c = obs.conditions()
    print(f"{len(t)} samples at {1000 * dt:.2f} ms, {gaps} gaps, mean tilt {math.degrees(Y[:, 2].mean()):+.2f} deg")
    print("one-step prediction error, RMS over the second half (x, xdot, tilt, rate):")
    half = E[len(E) // 2 :]
    print("  DMSO         ", np.sqrt((half**2).mean(0)).round(5))
    open_loop = Y[1:] - (Y[:-1] @ F.T + np.outer(d["u_mv"][:-1] / 1000, G))
    print("  model alone  ", np.sqrt((open_loop[len(open_loop) // 2 :] ** 2).mean(0)).round(5))
    print(f"Corollary 3.2: sigma_max(A) = {c.sigma_max_A:.3f}, phi_max^2 = {c.phi_max2_realized:.2f}, "
          f"gamma = {c.gamma:.4f} -> {'satisfied' if c.satisfied else 'VIOLATED'}")
    print(f"weight norm at the end {W[-1]:.4f} (growing steadily means leakage is needed)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", default="/dev/ttyUSB0")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("console").set_defaults(f=console)
    p = sub.add_parser("log")
    p.add_argument("file", type=Path)
    p.add_argument("-t", "--seconds", type=float, default=20)
    p.set_defaults(f=log)
    sub.add_parser("signs").set_defaults(f=signs)
    p = sub.add_parser("motor")
    p.add_argument("side", choices=("left", "right"))
    p.add_argument("--out", type=Path)
    p.set_defaults(f=motor)
    p = sub.add_parser("swing")
    p.add_argument("--mass", type=float, required=True, help="kg, everything that swings")
    p.add_argument("--distance", type=float, required=True, help="m, pivot to center of gravity")
    p.set_defaults(f=swing)
    p = sub.add_parser("dump")
    p.add_argument("file", type=Path)
    p.set_defaults(f=dump)
    p = sub.add_parser("replay")
    p.add_argument("file", type=Path)
    p.set_defaults(f=replay)
    a = ap.parse_args()
    bot = None if a.cmd == "replay" else Robot(a.port)
    try:
        a.f(bot, a)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
