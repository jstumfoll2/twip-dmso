"""Yahboom's published plant model against ours: equations, gains, and closed loop.

    uv run python scripts/compare_yahboom_model.py

Prints the tables of docs/yahboom/MODEL_COMPARISON.md.
"""

import itertools
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from twip.baseline import ComplementaryEstimator, LQRController, SimConfig, design_lqr, simulate
from twip.dynamics import linear_model
from twip.firmware import FirmwareCore, FirmwareInLoop
from twip.params import CORRECTED
from twip.sensors import DEG
from twip.yahboom import (
    ALPHA,
    CONSTANTS,
    DESIGN_Q,
    DESIGN_R,
    DT,
    FIRMWARE_K,
    YAHBOOM,
    YAHBOOM_PUBLISHED,
    actuator_config,
    firmware_voltage_gain,
    sensor_config,
    torque_form,
    yahboom_in_our_convention,
    yahboom_lqr,
)


def fastest(A):
    return max(np.linalg.eigvals(A).real)


def main() -> None:
    np.set_printoptions(precision=4, suppress=True, linewidth=120)

    print("1. LQR gain from Yahboom's model [x, xdot, tilt, rate, yaw, yaw rate]")
    print("   recomputed ", yahboom_lqr()[0])
    print("   in firmware", FIRMWARE_K)

    print("\n2. Plant with torque per wheel as input (our sign: tilt positive backward)")
    (Ay, By), (A, B) = yahboom_in_our_convention(), torque_form(YAHBOOM_PUBLISHED)
    _, Bm2 = torque_form(YAHBOOM_PUBLISHED, "rev8")
    for name, y, o, m2 in (
        ("xdd / tilt", Ay[1, 2], A[1, 2], A[1, 2]), ("thdd / tilt", Ay[3, 2], A[3, 2], A[3, 2]),
        ("xdd / torque", By[1, 0], B[1, 0], Bm2[1, 0]), ("thdd / torque", By[3, 0], B[3, 0], Bm2[3, 0]),
    ):
        print(f"   {name:14s} Yahboom {y:10.4f}   ours {o:10.4f}   reversed reaction sign (M2) {m2:10.4f}")

    print("\n3. What each missing effect does (fastest unstable pole, voltage input gains)")
    full = replace(YAHBOOM, Jr=0.0)
    for name, Am, Bm in (
        ("Yahboom: torque input", A, None),
        ("+ motor resistance and back-EMF", *linear_model(YAHBOOM_PUBLISHED)),
        ("+ slab inertia with full length", *linear_model(full)),
        ("+ rotor inertia (design model)", *linear_model(YAHBOOM)),
        ("thesis robot, for scale", *linear_model(CORRECTED)),
    ):
        s = fastest(Am)
        gains = "" if Bm is None else f"  xdd/V {Bm[1, 0]:6.2f}  thdd/V {Bm[3, 0]:7.2f}"
        print(f"   {name:34s} pole {s:5.2f} /s (doubles in {1000 * np.log(2) / s:3.0f} ms){gains}")
    print(f"   body inertia about the CG: Yahboom {CONSTANTS.J:.2e}, full-length slab {CONSTANTS.J_full_length:.2e} kg m^2")

    print("\n4. The two controllers as motor voltage, V = -K x")
    Ky, offset = firmware_voltage_gain()
    Ko = design_lqr(YAHBOOM, DT, DESIGN_Q, DESIGN_R)
    print("   Yahboom firmware", Ky, f"plus {offset:.1f} V added to every nonzero command")
    print("   ours            ", Ko)

    print("\n5. Same start (3 deg), same sensors and filter; last 5 s of 10: RMS tilt, peak |x|, peak V over the run")
    plants = {
        "Yahboom numbers": (YAHBOOM_PUBLISHED, None),
        "design model": (YAHBOOM, None),
        "weak motor, 0.5 V deadzone": (replace(YAHBOOM, km=0.7 * YAHBOOM.km, Jr=3e-4, l=1.2 * YAHBOOM.l), 0.5),
        "heavy rotor, 0.5 V deadzone": (replace(YAHBOOM, Jr=1.2e-3), 0.5),
    }
    for pn, (p, dz) in plants.items():
        for cn, K in (("Yahboom gains", Ky), ("our LQR", Ko)):
            cfg = SimConfig(dt=DT, duration=10, x0=(0, 0, 3 * DEG, 0), plant=p, sensors=sensor_config(p),
                            actuator=actuator_config(deadzone=dz))
            r = simulate(LQRController(K), ComplementaryEstimator(ALPHA, p.r), cfg)
            m = r.metrics(5.0)
            text = "fell" if r.fell else (f"{m['rms_tilt_deg']:.2f} deg  {abs(r.x[0]).max():.3f} m  {abs(r.v_applied).max():.1f} V")
            print(f"   {pn:28s} {cn:14s} {text}")

    print("\n6. The firmware's C code in simulation on 48 plants: Jr 1..12e-4, km x0.7..1.3,")
    print("   CG height x0.8..1.3, deadzone 0 or 0.5 V. Survived 8 s, and median RMS tilt")
    with tempfile.TemporaryDirectory() as build, ProcessPoolExecutor() as pool:
        FirmwareCore(Path(build))  # compile once, before the workers load it
        for name, settings in MODES.items():
            jobs = [(build, settings, *g) for g in GRID]
            tilt = [t for t in pool.map(survive, jobs, chunksize=4) if t is not None]
            print(f"   {name:24s} {len(tilt)}/{len(GRID)}   {np.median(tilt):.2f} deg")


MODES = {
    "LQR": {}, "LQR + DMSO": dict(fb=1), "Kalman + LQR": dict(est=1),
    "backstepping": dict(ctl=1), "backstepping + DMSO": dict(ctl=1, fb=1), "backstepping + networks": dict(ctl=2),
}
GRID = list(itertools.product((1e-4, 3e-4, 6e-4, 12e-4), (0.7, 1.0, 1.3), (0.8, 1.3), (None, 0.5)))


def survive(job):
    build, settings, Jr, km, l, dz = job
    p = replace(YAHBOOM, Jr=Jr, km=km * YAHBOOM.km, l=l * YAHBOOM.l)
    core = FirmwareCore(Path(build))
    core.set(**settings)
    loop = FirmwareInLoop(core)
    r = simulate(loop, loop, SimConfig(dt=DT, duration=8, x0=(0, 0, 3 * DEG, 0), plant=p, sensors=sensor_config(p),
                                       actuator=actuator_config(deadzone=dz)))
    tilt = r.metrics(4.0)["rms_tilt_deg"]
    return None if r.fell or tilt > 3 else tilt


if __name__ == "__main__":
    main()
