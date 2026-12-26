"""Compute the controller, filter and observer constants for the Yahboom robot from
``firmware/yahboom/robot.json`` and write ``firmware/yahboom/core/design.c``.

    uv run python scripts/gen_yahboom_firmware.py
"""

import argparse
from pathlib import Path

import numpy as np

from twip.dynamics import linear_model
from twip.firmware import FIRMWARE_DIR, design_constants, load_robot, render_design_c

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--robot", type=Path, default=FIRMWARE_DIR / "robot.json")
ap.add_argument("--out", type=Path, default=FIRMWARE_DIR / "core" / "design.c")
args = ap.parse_args()

p, h = load_robot(args.robot)
const = design_constants(p, h)
text, ident = render_design_c(const)
args.out.write_text(text)

A, B = linear_model(p)
K = const["K"]
with np.printoptions(precision=4, suppress=True):
    print(f"design {ident:08x} -> {args.out}")
    print(f"  fall time constant   {1 / max(np.linalg.eigvals(A).real):.3f} s")
    print(f"  LQR gain K           {K}  (V per m, m/s, rad, rad/s)")
    print(f"  closed-loop poles    {np.sort_complex(np.linalg.eigvals(A - B @ K[None]))}")
    print(f"  yaw gain             {const['Kyaw']}")
    print(f"  steady 0.1 m/s       tilt {np.degrees(const['th_ss'] * 0.1):.3f} deg, {const['u_ss'] * 0.1:.3f} V")
