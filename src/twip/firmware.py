"""Bridge between the Python designs and the Yahboom firmware in ``firmware/yahboom``.

* :func:`design_constants` computes every number the C core needs from a
  ``robot.json`` parameter file, using the same classes as the simulations.
* :func:`render_design_c` writes them as ``core/design.c``.
* :class:`FirmwareCore` compiles the core for this computer and runs it through ctypes,
  so the simulation can close the loop around the code that runs on the robot.
"""

from __future__ import annotations

import ctypes
import json
import math
import subprocess
import zlib
from pathlib import Path

import numpy as np
from scipy.linalg import solve_discrete_are

from .baseline import KalmanEstimator, design_lqr
from .control import c2d_zoh, lqrd
from .controllers import FLAT_GAINS, CommandFilteredBackstepping, TrackingModel
from .dynamics import linear_model
from .observers import DMSO
from .params import RobotParams
from .yahboom import ALPHA, COUNTS_PER_REV, DESIGN_Q, DESIGN_R, DT, sensor_config

FIRMWARE_DIR = Path(__file__).resolve().parents[2] / "firmware" / "yahboom"

_JSON_FIELDS = {
    "mass_body_kg": "Mp", "mass_wheel_kg": "Mw", "wheel_radius_m": "r", "cg_height_m": "l",
    "inertia_body_cg_kgm2": "Ip", "motor_R_ohm": "R", "motor_km_Nm_per_A": "km",
    "motor_ke_Vs_per_rad": "ke", "rotor_inertia_at_wheel_kgm2": "Jr",
}


def load_robot(path: Path | None = None) -> tuple[RobotParams, float]:
    """``(parameters, imu height)`` from a ``robot.json``."""
    d = json.loads(Path(path or FIRMWARE_DIR / "robot.json").read_text())
    for key in [*_JSON_FIELDS, "track_m", "imu_height_m"]:
        if key not in d:
            raise KeyError(f"{path}: missing {key}")
        if not (isinstance(d[key], (int, float)) and math.isfinite(d[key])) or d[key] < 0:
            raise ValueError(f"{path}: {key} must be a non-negative number, got {d[key]!r}")
    values = {ours: float(d[theirs]) for theirs, ours in _JSON_FIELDS.items()}
    for key in ("Mp", "Mw", "r", "l", "Ip", "R", "km"):
        if values[key] == 0:
            raise ValueError(f"{path}: {key} must be greater than zero")
    # Yaw inertia is not worth measuring: the yaw loop only keeps the wheels together.
    return RobotParams(**values, Iz=values["Ip"], d=float(d["track_m"]) / 2), float(d["imu_height_m"])


def yaw_gain(p: RobotParams, dt: float = DT) -> np.ndarray:
    """LQR gain ``[V/m, V s/m]`` that holds the wheel travel difference at zero.

    State: half the travel difference ``s`` and its rate; input: half the voltage
    difference.  With ``psi = s/d``, ``J psi'' = 2 d T / r``.
    """
    J = p.Iz + 2 * p.d**2 * (p.Mw + (p.Iw + p.Jr) / p.r**2)
    gain = 2 * p.d**2 * p.km / (p.R * p.r * J)
    A = np.array([[0.0, 1.0], [0.0, -gain * p.ke / p.r]])
    return lqrd(A, np.array([[0.0], [gain]]), np.diag([400.0, 1.0]), 1.0, dt).ravel()


def steady_kalman(p: RobotParams, imu_height: float, dt: float = DT) -> tuple[KalmanEstimator, np.ndarray]:
    """The repository's Kalman filter and its converged gain (for a filter that corrects
    the prediction, ``x = xp + L (z - H xp - Dv v)``).

    ``tilt_std`` is 0.01 rad, not the class default of 0.1.  With the default the
    converged filter forgets a tilt error with a 50 s time constant, so a leftover gyro
    bias of 0.1 deg/s would tilt the estimate by degrees.  0.01 brings that to 14 s.
    """
    kf = KalmanEstimator(dt, p, sensor_config(p, imu_height=imu_height), tilt_std=0.01)
    P = solve_discrete_are(kf.F.T, kf.H.T, kf.Q, kf.R)
    return kf, np.linalg.solve(kf.H @ P @ kf.H.T + kf.R, kf.H @ P).T


def design_constants(p: RobotParams, imu_height: float, dt: float = DT) -> dict:
    """Every field of ``design_t`` except ``id``."""
    A, B = linear_model(p)
    F, G = c2d_zoh(A, B, dt)
    K = design_lqr(p, dt, DESIGN_Q, DESIGN_R)
    kf, L = steady_kalman(p, imu_height, dt)
    dmso = DMSO(F, G)
    per_mps = TrackingModel.build(p, 1.0, dt).steady_state()
    cfb = CommandFilteredBackstepping(K, TrackingModel.build(p, 0.0, dt), np.zeros(4), FLAT_GAINS, output="flat")
    g = FLAT_GAINS
    return dict(
        dt=dt, r=p.r, m_per_count=2 * math.pi * p.r / COUNTS_PER_REV, alpha=ALPHA ** (dt / DT), half_track=p.d,
        F=F, G=G.ravel(), K=K, Kyaw=yaw_gain(p, dt), th_ss=per_mps[0], u_ss=per_mps[1],
        drag_tilt=-2 * p.km / (p.R * p.Mp * p.g * p.l),
        Km=dmso.Km, gamma=dmso.gamma, kappa=dmso.kappa, scale=dmso.basis.scales,
        L=L, H=kf.H, Dv=kf.Dv,
        a1=cfb.a1, a2=cfb.a2, a4=cfb.a4, b=cfb.b, w=cfb.w, A3=A[3, 1], A4=A[3, 2], A33=A[3, 3], B2=B[3, 0],
        c=np.array(g.c), filt_Ad=np.array([f.Ad for f in cfb.f]), filt_Bd=np.array([f.Bd for f in cfb.f]),
        g1=g.gamma[0], g2=g.gamma[1], k1=g.kappa[0], k2=g.kappa[1],
        V=np.array([n.V for n in cfb.nn]), W10=np.array([n.W1 for n in cfb.nn]),
    )


def _c_value(v) -> str:
    if np.ndim(v) == 0:
        s = f"{float(v):.9g}"
        return s + ("f" if any(ch in s for ch in ".e") else ".0f")
    return "{" + ", ".join(_c_value(x) for x in v) + "}"


def render_design_c(const: dict) -> tuple[str, int]:
    """C source for ``core/design.c`` and the design id stored in it."""
    body = ",\n".join(f"    .{k} = {_c_value(v)}" for k, v in const.items())
    ident = zlib.crc32(body.encode())
    return (
        "/* Generated by scripts/gen_yahboom_firmware.py from robot.json. Do not edit. */\n"
        f'#include "twip_core.h"\n\nconst design_t DESIGN = {{\n    .id = 0x{ident:08x}u,\n{body},\n}};\n',
        ident,
    )


class FirmwareCore:
    """The C core compiled for this computer."""

    FIELDS = ("u", "vl", "vr", "y0", "y1", "y2", "y3", "xh0", "xh1", "xh2", "xh3", "f0", "f1", "wnorm")

    def __init__(self, build_dir: Path, design_c: Path | None = None):
        lib = Path(build_dir) / "libtwipcore.so"
        if not lib.exists():
            src = [FIRMWARE_DIR / "core" / "twip_core.c", design_c or FIRMWARE_DIR / "core" / "design.c",
                   FIRMWARE_DIR / "host" / "host_api.c"]
            subprocess.run(["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-shared",
                            "-fPIC", f"-I{FIRMWARE_DIR / 'core'}", "-o", str(lib), *map(str, src), "-lm"], check=True)
        self._l = l = ctypes.CDLL(str(lib))
        l.h_new.restype = ctypes.c_void_p
        l.h_free.argtypes = [ctypes.c_void_p]
        l.h_set.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_float]
        l.h_get.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        l.h_get.restype = ctypes.c_float
        l.h_design_id.restype = ctypes.c_uint32
        for f in (l.h_idle, l.h_start):
            f.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        l.h_step.argtypes = [ctypes.c_void_p] * 4
        self._c = l.h_new()
        self._out = np.zeros(len(self.FIELDS), np.float32)

    def __del__(self):
        if getattr(self, "_c", None):
            self._l.h_free(self._c)
            self._c = None

    @property
    def design_id(self) -> int:
        return self._l.h_design_id()

    def set(self, **values: float) -> None:
        for k, v in values.items():
            if not self._l.h_set(self._c, k.encode(), v):
                raise ValueError(f"firmware refused {k}={v}")

    def get(self, name: str) -> float:
        return self._l.h_get(self._c, name.encode())

    @staticmethod
    def _args(accel_tilt, gyro, cl, cr):
        return np.array([accel_tilt, gyro], np.float32), np.array([cl, cr], np.int32)

    def idle(self, accel_tilt: float, gyro: float, cl: int, cr: int) -> None:
        a, n = self._args(accel_tilt, gyro, cl, cr)
        self._l.h_idle(self._c, a.ctypes.data, n.ctypes.data)

    def start(self, accel_tilt: float, gyro: float, cl: int, cr: int) -> None:
        a, n = self._args(accel_tilt, gyro, cl, cr)
        self._l.h_start(self._c, a.ctypes.data, n.ctypes.data)

    def step(self, accel_tilt: float, gyro: float, cl: int, cr: int) -> dict[str, float]:
        a, n = self._args(accel_tilt, gyro, cl, cr)
        self._l.h_step(self._c, a.ctypes.data, n.ctypes.data, self._out.ctypes.data)
        return dict(zip(self.FIELDS, map(float, self._out)))


class FirmwareInLoop:
    """Adapter that lets :func:`twip.baseline.simulate` run the C core as both estimator
    and controller.  ``simulate`` passes the summed encoder count of both wheels when the
    sensor model uses ``2 * COUNTS_PER_REV`` (see :func:`twip.yahboom.sensor_config`)."""

    def __init__(self, core: FirmwareCore):
        self.core, self.started = core, False
        self.out: dict[str, float] = {}

    def initialize(self, x0) -> None:
        self.started = False

    def update(self, m, v_prev: float) -> np.ndarray:
        total = int(m.counts)
        cl = total // 2
        args = (m.accel_tilt, m.gyro_rate, cl, total - cl)
        if not self.started:
            self.core.start(*args)
            self.started = True
        self.out = self.core.step(*args)
        return np.array([self.out[f"y{i}"] for i in range(4)])

    def __call__(self, xhat: np.ndarray, k: int) -> float:
        return 0.5 * (self.out["vl"] + self.out["vr"])


# ---------------------------------------------------------------------------
# the whole application against a fake board


class _Fake(ctypes.Structure):
    _fields_ = [
        ("cl", ctypes.c_int32), ("cr", ctypes.c_int32), ("imu", ctypes.c_int16 * 6), ("vbat", ctypes.c_float),
        ("imu_ok", ctypes.c_int32), ("key", ctypes.c_int32),
        ("vl", ctypes.c_float), ("vr", ctypes.c_float),
        ("motors_on", ctypes.c_int32), ("buzzer", ctypes.c_int32), ("led", ctypes.c_int32),
        ("pad", ctypes.c_uint8 * 9),
    ]


class FirmwareApp:
    """``target/app.c`` compiled for this computer.  Its state is static, as on the
    robot, so every instance compiles and loads its own copy of the library."""

    def __init__(self, build_dir: Path):
        lib = Path(build_dir) / "libtwipapp.so"
        src = [FIRMWARE_DIR / d for d in ("core/twip_core.c", "core/design.c", "target/app.c", "target/pad.c", "target/phone.c", "host/fake_board.c")]
        subprocess.run(["cc", "-O2", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off", "-shared", "-fPIC",
                        "-Wl,-Bsymbolic", f"-I{FIRMWARE_DIR / 'core'}", f"-I{FIRMWARE_DIR / 'target'}", "-o", str(lib),
                        *map(str, src), "-lm"], check=True)
        self._l = ctypes.CDLL(str(lib))
        self._l.h_fake.restype = ctypes.POINTER(_Fake)
        self._l.h_command.argtypes = [ctypes.c_char_p]
        self._l.h_take.restype = self._l.h_phone_take.restype = ctypes.c_uint32
        self._l.h_phone.argtypes = [ctypes.c_char_p]
        self.board = self._l.h_fake().contents
        self.set_attitude(0.0, 0.0)
        self._buf = ctypes.create_string_buffer(1 << 20)
        self.text: list[str] = []
        self.telemetry: list[bytes] = []
        self.capture: list[bytes] = []
        self._l.app_init()
        self._collect()

    def set_attitude(self, accel_tilt: float, rate: float) -> None:
        """IMU readings for a backward tilt (rad) and rate (rad/s), in the chip's axes."""
        self.board.imu[:] = [0, round(16384 * math.sin(accel_tilt)), round(16384 * math.cos(accel_tilt)),
                             round(math.degrees(rate) * 65.5), 0, 0]

    def _collect(self) -> None:
        n = self._l.h_take(self._buf)
        raw, i = ctypes.string_at(self._buf, n), 0
        while i < len(raw):
            kind, n = raw[i], raw[i + 1]
            body = raw[i + 2 : i + 2 + n]
            i += 2 + n
            if kind == 2:
                self.text.append(body.decode())
            else:
                (self.telemetry if kind == 1 else self.capture).append(body)

    def tick(self, n: int = 1) -> None:
        for _ in range(n):
            self._l.h_tick()
            self._l.app_poll()
        self._collect()

    def phone(self, text: str) -> None:
        """Bytes that arrive from the Bluetooth module."""
        self._l.h_phone(text.encode())

    def phone_lines(self) -> list[str]:
        """What the robot sent to the phone since the last call."""
        n = self._l.h_phone_take(self._buf)
        return ctypes.string_at(self._buf, n).decode().splitlines()

    def command(self, line: str) -> list[str]:
        """Send a line and return the replies."""
        before = len(self.text)
        self._l.h_command(line.encode())
        self._l.app_poll()
        self._collect()
        return self.text[before:]
