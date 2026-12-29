"""Serial protocol of the Yahboom firmware, and the Stage 0 fits made from its logs.

The frame layout is the one in ``firmware/yahboom/target/link_uart.h`` and ``app.c``.
Nothing here needs pyserial, which only ``scripts/robot.py`` imports.
"""

from __future__ import annotations

import csv
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BAUD = 460800
TELEMETRY, TEXT, CAPTURE = 1, 2, 3
STATES = ("calibrating", "idle", "arming", "armed", "test", "ramp")
GYRO_DPS_PER_LSB = 1 / 65.5
ACCEL_G_PER_LSB = 1 / 16384

_TEL = struct.Struct("<IIii6h3h2H4B11f")
TEL_FIELDS = (
    "seq t_us count_left count_right ax ay az gx gy gz vl_mv vr_mv u_mv vbat_mv work_us state stop mode flags "
    "x xdot theta thetadot xh_x xh_xdot xh_theta xh_thetadot fhat_xdot fhat_thetadot wnorm"
).split()
_CAP_HEAD = struct.Struct("<HHH")
_CAP = struct.Struct("<10h")
CAP_FIELDS = "ay az gx count_left count_right u_mv vl_mv vr_mv fhat_xdot fhat_thetadot".split()


def crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE."""
    c = 0xFFFF
    for b in data:
        c ^= b << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021 if c & 0x8000 else c << 1) & 0xFFFF
    return c


class FrameParser:
    """Feed it bytes, get back ``(type, payload)`` for every frame with a valid CRC."""

    def __init__(self):
        self.buf = bytearray()
        self.bad = 0

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        self.buf += data
        frames = []
        while True:
            i = self.buf.find(b"\xa5\x5a")
            if i < 0:
                del self.buf[: max(0, len(self.buf) - 1)]
                return frames
            del self.buf[:i]
            if len(self.buf) < 4 or len(self.buf) < 6 + self.buf[3]:
                return frames
            n = self.buf[3]
            body, crc = bytes(self.buf[2 : 4 + n]), int.from_bytes(self.buf[4 + n : 6 + n], "little")
            if crc16(body) == crc:
                frames.append((body[0], body[2:]))
                del self.buf[: 6 + n]
            else:
                self.bad += 1
                del self.buf[:2]


def telemetry(payload: bytes) -> dict[str, float]:
    return dict(zip(TEL_FIELDS, _TEL.unpack(payload)))


class CaptureCollector:
    """Puts the pieces of a ``dump`` back together."""

    def __init__(self):
        self.rows: dict[int, tuple] = {}
        self.total, self.div = 0, 1

    def feed(self, payload: bytes) -> None:
        first, self.total, self.div = _CAP_HEAD.unpack_from(payload)
        for j, off in enumerate(range(_CAP_HEAD.size, len(payload), _CAP.size)):
            self.rows[first + j] = _CAP.unpack_from(payload, off)

    def table(self, dt: float = 0.005) -> list[dict[str, float]]:
        if len(self.rows) != self.total:
            raise ValueError(f"dump incomplete: {len(self.rows)} of {self.total} records")
        out = []
        for i in range(self.total):
            row = dict(zip(CAP_FIELDS, self.rows[i]))
            row["fhat_xdot"] *= 1e-4
            row["fhat_thetadot"] *= 1e-3
            out.append({"t_us": round(i * self.div * dt * 1e6), **row})
        return out


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> dict[str, np.ndarray]:
    a = np.genfromtxt(path, delimiter=",", names=True)
    return {n: np.atleast_1d(a[n]).astype(float) for n in a.dtype.names}


# ---------------------------------------------------------------------------
# Stage 0


@dataclass
class StepFit:
    volts: float
    speed: float  # rad/s, steady
    tau: float  # s


def fit_step(t: np.ndarray, angle: np.ndarray, volts: float) -> StepFit:
    """First-order speed response fitted to the wheel angle after a voltage step at ``t=0``."""
    from scipy.optimize import curve_fit

    def model(t, w, tau, a0):
        return a0 + w * (t - tau * (1 - np.exp(-t / tau)))

    w0 = (angle[-1] - angle[len(angle) // 2]) / (t[-1] - t[len(t) // 2])
    (w, tau, _), _ = curve_fit(model, t, angle, p0=(w0, 0.05, angle[0]), bounds=((-200, 1e-3, -np.inf), (200, 2, np.inf)))
    return StepFit(volts, float(w), float(tau))


def motor_constants(fits: list[StepFit], R: float, km: float, Iw: float) -> dict[str, float]:
    """``ke`` and the friction voltage from steady speeds (``V = ke w + Vf sign w``), and the
    rotor inertia at the wheel from the time constant (``tau = (Iw + Jr) R / (km ke)``)."""
    w, V = np.array([f.speed for f in fits]), np.array([f.volts for f in fits])
    (ke, vf), *_ = np.linalg.lstsq(np.column_stack([w, np.sign(w)]), V, rcond=None)
    tau = float(np.median([f.tau for f in fits]))
    return {"ke": float(ke), "friction_V": float(vf), "tau": tau, "Jr": tau * km * float(ke) / R - Iw}


def swing_period(t: np.ndarray, rate: np.ndarray) -> float:
    """Period of a decaying swing, from interpolated zero crossings of the gyro rate."""
    r = rate - np.mean(rate)
    k = max(1, round(0.02 / np.median(np.diff(t))))
    r = np.convolve(r, np.ones(k) / k, "same")
    up = np.flatnonzero((r[:-1] < 0) & (r[1:] >= 0))
    if len(up) < 4:
        raise ValueError("fewer than three full swings in the log")
    cross = t[up] - r[up] * (t[up + 1] - t[up]) / (r[up + 1] - r[up])
    periods = np.diff(cross)
    good = np.median(periods)
    if np.any(np.abs(periods - good) > 0.2 * good):
        raise ValueError("uneven swings: start the log after the release and stop it before the catch")
    return float(np.mean(periods))


def inertia_from_swing(period: float, mass: float, distance: float, g: float = 9.81) -> float:
    """Inertia about the CG for a body hung ``distance`` above its CG (thesis eq. A.1)."""
    I = mass * g * distance * (period / (2 * math.pi)) ** 2 - mass * distance**2
    if I <= 0:
        raise ValueError("negative inertia: check the mass, the distance and the period")
    return I
