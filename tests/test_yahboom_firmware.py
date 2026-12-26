"""The firmware's C core, compiled for this computer, against the Python designs."""

import json
import shutil
from dataclasses import replace

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

from twip.baseline import ComplementaryEstimator, LQRController, SimConfig, simulate
from twip.controllers import FLAT_GAINS, CommandFilteredBackstepping, TrackingModel
from twip.control import c2d_zoh
from twip.dynamics import linear_model
from twip.firmware import (
    FIRMWARE_DIR,
    FirmwareCore,
    FirmwareInLoop,
    design_constants,
    load_robot,
    render_design_c,
    steady_kalman,
)
from twip.observers import DMSO
from twip.sensors import DEG, Measurement
from twip.yahboom import ALPHA, COUNTS_PER_REV, DT, YAHBOOM, actuator_config, sensor_config

pytestmark = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")

P, H_IMU = load_robot()
CONST = design_constants(P, H_IMU)
MPC = CONST["m_per_count"]


@pytest.fixture(scope="session")
def build(tmp_path_factory):
    return tmp_path_factory.mktemp("core")


@pytest.fixture
def core(build):
    return FirmwareCore(build)


def recorded(n=400, seed=1):
    """Sensor readings with plausible sizes; the filters need no real motion to be compared."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * DT
    th = 0.08 * np.sin(5 * t) + 0.02 * np.sin(31 * t)
    acc = th + rng.normal(scale=0.01, size=n)
    gyro = np.gradient(th, DT) + rng.normal(scale=0.01, size=n)
    c = np.round(900 * np.sin(1.3 * t)).astype(int)
    return acc, gyro, c + rng.integers(-1, 2, n), c


def meas(acc, gyro, cl, cr, prev):
    pos = (cl + cr) / 2 * MPC
    return Measurement(-np.sin(acc), np.cos(acc), gyro / DEG, cl + cr, pos, 0.0 if prev is None else (pos - prev) / DT, DT)


def run_core(core, data):
    core.start(*[float(d[0]) if i < 2 else int(d[0]) for i, d in enumerate(data)])
    return [core.step(float(a), float(g), int(l), int(r)) for a, g, l, r in zip(*data)]


def vec(out, name, n=4):
    return np.array([[o[f"{name}{i}"] for i in range(n)] for o in out])


def test_committed_design_is_current():
    text, _ = render_design_c(CONST)
    committed = (FIRMWARE_DIR / "core" / "design.c").read_text()

    def numbers(s):
        import re

        body = s.split(".dt", 1)[1]
        return np.array([float(x) for x in re.findall(r"(?<![\w.])-?\d+\.?\d*(?:e[-+]?\d+)?(?=f)", body)])

    # Compared as numbers: the last digit may differ between linear algebra libraries.
    a, b = numbers(text), numbers(committed)
    assert a.shape == b.shape and a.size > 300
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7, err_msg="run scripts/gen_yahboom_firmware.py")


def test_robot_json_against_the_repository_model():
    """Fields not measured yet hold the repository's values; measured ones are near them."""
    source = json.loads((FIRMWARE_DIR / "robot.json").read_text())
    names = {"Mp": "mass_body_kg", "Mw": "mass_wheel_kg", "r": "wheel_radius_m", "l": "cg_height_m",
             "Ip": "inertia_body_cg_kgm2", "R": "motor_R_ohm", "km": "motor_km_Nm_per_A",
             "ke": "motor_ke_Vs_per_rad", "Jr": "rotor_inertia_at_wheel_kgm2"}
    for f, name in names.items():
        measured = source["_source"][name].startswith("measured")
        assert getattr(P, f) == pytest.approx(getattr(YAHBOOM, f), rel=0.7 if measured else 1e-3), f


def python_filter(data):
    """``(state at core_start, states after each core_step)``."""
    est = ComplementaryEstimator(ALPHA, P.r)
    ys = []
    # core_start runs the filter once on the first sample before the first step
    m = meas(*[d[0] for d in data], None)
    x0 = est.update(m, 0.0)
    prev = m.pos
    for row in zip(*data):
        m = meas(*row, prev)
        prev = m.pos
        ys.append(est.update(m, 0.0))
    return x0, np.array(ys)


def test_complementary_filter_and_lqr(core):
    data = recorded()
    core.set(vmax=11)
    out = run_core(core, data)
    _, y = python_filter(data)
    np.testing.assert_allclose(vec(out, "y"), y, atol=2e-5)
    u = np.clip([LQRController(CONST["K"])(yy, 0) for yy in y], -11, 11)
    np.testing.assert_allclose([o["u"] for o in out], u, atol=1e-3)


def test_dmso(core):
    data = recorded()
    out = run_core(core, data)
    y, u = vec(out, "y").astype(float), [o["u"] for o in out]
    F, G = c2d_zoh(*linear_model(P), DT)
    d = DMSO(F, G)
    d.initialize(y[0])
    xh, fh = [], []
    for yy, uu in zip(y, u):
        xh.append(d.step(yy, uu))
        fh.append(d.fhat.copy())
    np.testing.assert_allclose(vec(out, "xh"), xh, atol=1e-4 * np.abs(xh).max())
    np.testing.assert_allclose(vec(out, "f", 2), fh, atol=1e-4 * np.abs(fh).max())
    assert out[-1]["wnorm"] == pytest.approx(np.linalg.norm(d.W), rel=1e-3)
    assert d.conditions().satisfied  # Corollary 3.2 holds for the exported gains


def test_kalman_is_the_converged_filter(core):
    data = recorded()
    core.set(est=1)
    out = run_core(core, data)
    kf, L = steady_kalman(P, H_IMU)
    x, _ = python_filter(data)
    prev = (data[2][0] + data[3][0]) / 2 * MPC
    for k in range(len(out)):
        m = meas(*[d[k] for d in data], prev)
        prev, v = m.pos, out[k - 1]["u"] if k else 0.0
        z = np.array([m.pos, m.vel, m.accel_tilt, m.gyro_rate])
        xp = kf.F @ x + kf.G * v
        x = xp + L @ (z - kf.H @ xp - kf.Dv * v)
        np.testing.assert_allclose([out[k][f"y{i}"] for i in range(4)], x, atol=1e-4 * (1 + np.abs(x).max()))
    # The repository's covariance recursion stays put at this gain (its slowest mode
    # takes minutes to converge, so the test starts it there).
    P_ss = solve_discrete_are(kf.F.T, kf.H.T, kf.Q, kf.R)
    kf.P = (np.eye(4) - L @ kf.H) @ P_ss
    before = kf.P.copy()
    kf.x = np.zeros(4)
    kf.update(meas(0.0, 0.0, 0, 0, 0.0), 0.0)
    np.testing.assert_allclose(kf.P, before, rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("networks", [False, True])
def test_backstepping(core, networks):
    data = recorded(200)
    core.set(ctl=2 if networks else 1, vmax=11, vdes=0.1)
    out = run_core(core, data)
    y = vec(out, "y").astype(float)
    x0, _ = python_filter(data)
    m = TrackingModel.build(P, 0.1, DT)
    c = CommandFilteredBackstepping(CONST["K"], m, x0, FLAT_GAINS, networks=networks, output="flat")
    u = np.array([c(yy, k) for k, yy in enumerate(y)])
    got = np.array([o["u"] for o in out])
    np.testing.assert_allclose(got, np.clip(u, -11, 11), atol=2e-3 * max(1, np.abs(np.clip(u, -11, 11)).max()))
    if networks:
        assert np.linalg.norm(c.nn[0].W2) > 0 and np.linalg.norm(c.nn[1].W2) > 0


def test_yaw_loop_and_deadzone(core):
    core.start(0.0, 0.0, 0, 0)
    o = core.step(0.0, 0.0, -50, 50)  # right wheel ahead: push left forward, right back
    assert o["vl"] > 0 > o["vr"] and o["vl"] == pytest.approx(-o["vr"], abs=1e-5)
    core.set(dz=0.5)
    o = core.step(0.0, 0.0, -400, 400)
    assert o["vl"] == pytest.approx(2.5, abs=1e-4)  # 2 V limit + 0.5 V


@pytest.mark.parametrize("name,value", [("vmax", 12), ("dz", -1), ("trim", 1), ("vdes", 2), ("est", 0.5), ("nope", 1), ("k1", np.nan)])
def test_refuses_bad_settings(core, name, value):
    with pytest.raises(ValueError):
        core.set(**{name: value})


CASES = {"lqr": {}, "lqr+dmso": dict(fb=1), "kalman": dict(est=1), "backstepping": dict(ctl=1), "backstepping+nn": dict(ctl=2)}


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("plant", ["nominal", "weak"])
def test_firmware_balances_in_simulation(core, name, plant):
    truth = YAHBOOM if plant == "nominal" else replace(YAHBOOM, km=0.8 * YAHBOOM.km, Jr=3e-4, l=1.15 * YAHBOOM.l)
    core.set(**CASES[name])
    loop = FirmwareInLoop(core)
    cfg = SimConfig(dt=DT, duration=6, x0=(0, 0, 3 * DEG, 0), plant=truth, sensors=sensor_config(truth),
                    actuator=actuator_config(deadzone=0.3 if plant == "weak" else None))
    r = simulate(loop, loop, cfg)
    assert not r.fell
    assert r.metrics(3.0)["rms_tilt_deg"] < 1.5
    assert abs(r.x[0]).max() < 0.6


def test_counts_scale():
    assert COUNTS_PER_REV == 1320
    assert MPC == pytest.approx(0.1599e-3, rel=1e-3)


def test_turn_rate_is_followed_and_the_heading_then_held(core):
    J = P.Iz + 2 * P.d**2 * (P.Mw + (P.Iw + P.Jr) / P.r**2)
    gain = 2 * P.d**2 * P.km / (P.R * P.r * J)
    s = v = ud = 0.0
    core.start(0.0, 0.0, 0, 0)
    turned = []
    for k in range(1200):
        core.set(turn=1.5 if 100 <= k < 500 else 0.0)
        n = round(s / MPC)
        out = core.step(0.0, 0.0, -n, n)
        ud = 0.5 * (out["vr"] - out["vl"])
        for _ in range(10):
            v += gain * (ud - P.ke * v / P.r) * DT / 10
            s += v * DT / 10
        turned.append(s / P.d)
    assert turned[99] == 0
    assert max(turned) < 3.0 + 0.2
    assert turned[-1] == pytest.approx(3.0, abs=0.1)  # 1.5 rad/s for 2 s, left positive
