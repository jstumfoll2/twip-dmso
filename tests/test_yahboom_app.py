"""The firmware application (states, limits, commands, telemetry) on a fake board with a
simulated robot, and the host side of its serial protocol."""

import shutil

import numpy as np
import pytest

from twip.dynamics import accelerations, derivative
from twip.firmware import FirmwareApp, load_robot
from twip.integrators import rk4
from twip.robot_link import (
    CaptureCollector,
    FrameParser,
    crc16,
    fit_step,
    inertia_from_swing,
    motor_constants,
    read_csv,
    swing_period,
    telemetry,
    write_csv,
)
from twip.sensors import DEG, specific_force
from twip.yahboom import COUNTS_PER_REV, DT, YAHBOOM

needs_cc = pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
RAD_PER_COUNT = 2 * np.pi / COUNTS_PER_REV


class Robot:
    """The nonlinear plant wired to the fake board."""

    push = None  # external force: (xddot, thetaddot) for a state

    def __init__(self, app, tilt=0.0, offset=0.0):
        self.app, self.X, self.offset, self.v = app, np.array([0, 0, tilt, 0.0]), offset, 0.0
        self.held = True

    def run(self, seconds):
        p, b = YAHBOOM, self.app.board
        for _ in range(round(seconds / DT)):
            self.v = 0.5 * (b.vl + b.vr)
            if self.held:
                self.X[[1, 3]] = 0
                acc = (0.0, 0.0)
            else:
                v = self.v
                self.X = rk4(lambda t, x: derivative(x, v, p, disturbance=self.push), self.X, 0, DT, DT / 10)
                acc = accelerations(self.X, v, p, disturbance=self.push)
            ax, az = specific_force(self.X, *acc, 0.03)
            self.app.set_attitude(np.arctan2(-ax, az) + self.offset, self.X[3])
            b.cl = b.cr = round((self.X[0] / p.r + self.X[2]) / RAD_PER_COUNT)
            self.app.tick()
        return self

    def press(self):
        self.app.board.key = 1
        self.run(0.1)
        self.app.board.key = 0
        self.run(0.1)
        return self

    @property
    def state(self):
        return telemetry(self.app.telemetry[-1])["state"]


IDLE, ARMING, ARMED, TEST = 1, 2, 3, 4


@pytest.fixture
def app(tmp_path):
    return FirmwareApp(tmp_path)


@pytest.fixture
def robot(app):
    r = Robot(app).run(2.5)
    assert r.state == IDLE
    return r


def arm(robot):
    robot.press().run(0.5)
    assert robot.state == ARMED and robot.app.board.motors_on
    robot.held = False
    return robot


@needs_cc
def test_calibration_waits_until_still(app):
    r = Robot(app)
    for i in range(40):
        app.set_attitude(0.0, 0.1 * (-1) ** i)
        app.tick(20)
    assert r.state == 0 and not app.board.motors_on
    app.set_attitude(0.0, 0.01)
    app.tick(450)
    assert r.state == IDLE
    app.tick(10)
    assert abs(telemetry(app.telemetry[-1])["thetadot"]) < 1e-3


@needs_cc
def test_arms_balances_and_stops_with_the_key(robot):
    arm(robot).run(8)
    assert robot.state == ARMED
    assert abs(robot.X[2]) < 1 * DEG and abs(robot.X[0]) < 0.05
    robot.press()
    assert robot.state == IDLE and not robot.app.board.motors_on
    assert any("stop: user" in t for t in robot.app.text)


@needs_cc
def test_autotrim_removes_an_imu_offset(app):
    r = Robot(app, offset=1.5 * DEG).run(2.5)
    r.X[2] = 0
    arm(r).run(20)
    assert r.state == ARMED
    away = abs(r.X[0])
    assert 0.1 < away < 0.5  # the offset holds it away from where it started
    r.press()
    assert "ok" in app.command("autotrim")[0]
    r.X[:] = 0
    r.held = True
    r.run(1)
    arm(r).run(20)
    assert abs(r.X[0]) < 0.1 * away + 0.01


@needs_cc
def test_does_not_arm_when_tilted_or_low_on_battery(robot):
    robot.X[2] = 10 * DEG
    robot.run(2).press().run(2)
    assert robot.state == ARMING and not robot.app.board.motors_on
    robot.run(10)
    assert robot.state == IDLE
    robot.X[2] = 0
    robot.app.board.vbat = 10.0
    robot.run(3).press().run(1)
    assert robot.state == IDLE and not robot.app.board.motors_on


@needs_cc
@pytest.mark.parametrize("fault,reason", [("tilt", "tilt"), ("imu", "imu"), ("dead imu", "imu"), ("battery", "battery"),
                                          ("lifted", "speed"), ("pushed", "travel"), ("command", "user")])
def test_stops(robot, fault, reason):
    arm(robot).run(1)
    b = robot.app.board
    if fault == "tilt":
        robot.held = True
        for deg in np.arange(0, 60, 0.5):  # caught and laid down
            robot.X[2] = deg * DEG
            robot.run(DT)
        robot.run(1)
    elif fault == "imu":
        b.imu_ok = 0
        robot.run(0.02)
    elif fault == "dead imu":
        for _ in range(4):
            b.imu[:] = [0] * 6
            robot.app.tick()
    elif fault == "battery":
        b.vbat = 9.0
        robot.run(1.5)
    elif fault == "lifted":
        robot.held = True
        for _ in range(100):  # wheels spin up in the air
            b.cl += 50
            b.cr += 50
            robot.app.tick()
    elif fault == "pushed":
        robot.held = True
        for _ in range(500):
            b.cl += 30
            b.cr += 30
            robot.app.tick()
    else:
        robot.app.command("stop")
        robot.app.tick(2)
    assert not b.motors_on
    robot.app.tick(3)
    assert any(f"stop: {reason}" in t for t in robot.app.text), robot.app.text[-3:]


@needs_cc
def test_one_bad_imu_sample_is_ridden_out(robot):
    arm(robot).run(1)
    robot.app.board.imu_ok = 0
    robot.run(0.01)
    robot.app.board.imu_ok = 1
    robot.run(2)
    assert robot.state == ARMED and abs(robot.X[2]) < 2 * DEG


@needs_cc
def test_stops_when_the_main_loop_hangs(robot):
    arm(robot)
    for _ in range(210):
        robot.app._l.h_tick()
    assert not robot.app.board.motors_on


@needs_cc
def test_motor_test_is_limited(robot):
    app, b = robot.app, robot.app.board
    assert "error" in app.command("test l 9 1")[0]
    assert "error" in app.command("test l 3 60")[0]
    assert app.command("test l 3 0.5")[0] == "ok"
    app.tick(5)
    assert b.vl == pytest.approx(3) and b.vr == 0
    assert "error" in app.command("set k1 0")[0]
    app.tick(110)
    assert not b.motors_on and robot.state == IDLE


@needs_cc
def test_ramp_reports_breakaway(robot):
    app, b = robot.app, robot.app.board
    app.command("ramp r")
    for _ in range(3000):
        if abs(b.vr) > 0.8:
            b.cr += 2 if b.vr > 0 else -2
        app.tick()
    report = [t for t in app.text if t.startswith("breakaway")]
    assert len(report) == 1
    fwd, back = (float(report[0].split()[i]) for i in (2, 5))
    assert 0.8 <= fwd < 0.95 and 0.8 <= back < 0.95


@needs_cc
def test_settings_and_save(robot):
    app = robot.app
    assert app.command("set k3 25.5") == ["ok"]
    assert "error" in app.command("set vmax 50")[0]
    assert "error" in app.command("nonsense")[0]
    assert "error" in app.command("set k3 abc")[0]
    assert app.command("save") == ["ok, saved"]
    app.command("defaults")
    assert "k3=25.5000" not in " ".join(app.command("status"))
    app._l.app_init()
    app._collect()
    assert any("saved settings loaded" in t for t in app.text)
    assert "k3=25.5000" in " ".join(app.command("status"))


@needs_cc
def test_capture_matches_telemetry(robot, tmp_path):
    arm(robot).run(10)
    robot.press()
    robot.app.command("dump")
    c = CaptureCollector()
    for f in robot.app.capture:
        c.feed(f)
    rows = c.table()
    assert len(rows) == 1500
    tel = [t for t in map(telemetry, robot.app.telemetry) if t["state"] == ARMED][-1500:]
    # the recorder's last record is the one written just before the stop
    np.testing.assert_array_equal([r["gx"] for r in rows], [t["gx"] for t in tel])
    np.testing.assert_allclose([r["u_mv"] for r in rows], [t["u_mv"] for t in tel])
    write_csv(tmp_path / "c.csv", rows)
    np.testing.assert_array_equal(read_csv(tmp_path / "c.csv")["ay"], [r["ay"] for r in rows])


def frame(kind, body):
    b = bytes([kind, len(body)]) + body
    return b"\xa5\x5a" + b + crc16(b).to_bytes(2, "little")


def test_parser_survives_noise_and_splits():
    assert crc16(b"123456789") == 0x29B1
    good = [(2, b"hello"), (1, bytes(range(86))), (2, b"\xa5\x5a")]
    corrupt = bytearray(frame(2, b"broken"))
    corrupt[6] ^= 1
    stream = b"\x00\xa5" + frame(*good[0]) + bytes(corrupt) + frame(*good[1]) + b"\xa5\x5a" + frame(*good[2])
    p, got = FrameParser(), []
    for i in range(0, len(stream), 7):
        got += p.feed(stream[i : i + 7])
    got += p.feed(frame(2, b"end" * 60))  # the stray header above needs bytes to be rejected
    assert [g for g in got if g in good] == good and p.bad >= 1


def test_motor_fit_recovers_the_simulated_motor():
    p, _ = load_robot()
    vf, tau = 0.4, (p.Iw + p.Jr) * p.R / (p.km * p.ke)
    t = np.arange(0, 1.5, DT)
    fits = []
    for V in (-6, -4, 4, 6):
        w = (V - np.sign(V) * vf) / p.ke
        a = w * (t - tau * (1 - np.exp(-t / tau)))
        fits.append(fit_step(t, np.round(a / RAD_PER_COUNT) * RAD_PER_COUNT, V))
    m = motor_constants(fits, p.R, p.km, p.Iw)
    assert m["ke"] == pytest.approx(p.ke, rel=0.01)
    assert m["friction_V"] == pytest.approx(vf, abs=0.03)
    assert m["Jr"] == pytest.approx(p.Jr, rel=0.03)


def test_swing_recovers_inertia():
    M, h, I = 0.93, 0.08, 1.5e-3
    w = np.sqrt(M * 9.81 * h / (I + M * h * h))
    t = np.arange(0, 12, DT)
    rate = 0.8 * np.exp(-0.1 * t) * np.sin(w * t) + 0.02 + np.random.default_rng(0).normal(scale=0.005, size=t.size)
    assert inertia_from_swing(swing_period(t, rate), M, h) == pytest.approx(I, rel=0.03)


# ------------------------------------------------------------------ PS2 controller

START, SELECT, R1 = 1 << 3, 1 << 0, 1 << 11


def pad(app, buttons=0, lx=128, ly=128, rx=128, ry=128, mode=0x73):
    keys = ~buttons & 0xFFFF
    app.board.pad[:] = [0xFF, mode, 0x5A, keys & 0xFF, keys >> 8, rx, ry, lx, ly]


def drive_mode(robot):
    pad(robot.app)
    assert robot.app.command("set pad 1") == ["ok"]
    robot.run(0.2)
    return robot


@needs_cc
def test_controller_arms_drives_and_stops(robot):
    app = drive_mode(robot).app
    pad(app, START)
    robot.run(0.1)
    pad(app)
    robot.run(0.6)
    assert robot.state == ARMED
    robot.held = False
    robot.run(2)
    x0 = robot.X[0]
    pad(app, ly=0)
    robot.run(4)
    assert robot.X[1] == pytest.approx(0.25, abs=0.05) and robot.X[0] - x0 > 0.5
    pad(app, ly=255)
    robot.run(4)
    assert robot.X[1] == pytest.approx(-0.25, abs=0.05)
    pad(app)
    robot.run(6)
    assert abs(robot.X[1]) < 0.03 and robot.state == ARMED
    pad(app, SELECT)
    robot.run(0.1)
    assert robot.state == IDLE and not app.board.motors_on


@needs_cc
def test_fast_button_stays_within_the_limits(robot):
    arm(drive_mode(robot)).run(2)
    for ly in (0, 255, 0):
        pad(robot.app, R1, ly=ly)
        robot.run(4)
        assert robot.state == ARMED
        assert abs(robot.X[1]) == pytest.approx(0.5, abs=0.1)


@needs_cc
def test_losing_the_controller_stops_the_driving_not_the_balancing(robot):
    arm(drive_mode(robot)).run(1)
    pad(robot.app, ly=0)
    robot.run(3)
    assert robot.X[1] > 0.2
    robot.app.board.pad[:] = [0xFF] * 9
    robot.run(6)
    assert robot.state == ARMED and abs(robot.X[1]) < 0.03
    assert "controller lost" in robot.app.text


@needs_cc
@pytest.mark.parametrize("frame", [[0] * 9, [0xFF] * 9, [0xFF, 0x41, 0x5A, 0, 0, 0, 0, 0, 0], [0xFF, 0x73, 0, 0, 0, 0, 0, 0, 0]])
def test_bad_frames_do_nothing(robot, frame):
    drive_mode(robot)
    robot.app.board.pad[:] = frame
    robot.run(1)
    assert robot.state == IDLE


@needs_cc
def test_controller_is_ignored_unless_enabled(robot):
    pad(robot.app, START, ly=0)
    robot.run(0.5)
    assert robot.state == IDLE
    arm(robot).run(3)
    assert abs(robot.X[0]) < 0.05
    assert "forward 0.25" in robot.app.command("pad")[0]


@needs_cc
def test_stick_held_while_arming_does_not_drive(robot):
    drive_mode(robot)
    pad(robot.app, ly=0)
    arm(robot).run(3)
    assert abs(robot.X[0]) < 0.05
    pad(robot.app)
    robot.run(0.2)
    pad(robot.app, ly=0)
    robot.run(3)
    assert robot.X[1] > 0.2


@needs_cc
@pytest.mark.parametrize("rx,sign", [(0, 1), (255, -1)])
def test_right_stick_turns_and_heading_then_holds(robot, rx, sign):
    """Stick left drives the right wheel forward: counterclockwise from above."""
    arm(drive_mode(robot)).run(1)
    b = robot.app.board
    pad(robot.app, rx=rx)
    robot.run(0.1)
    assert sign * (b.vr - b.vl) > 0.5
    pad(robot.app)
    robot.run(1)
    assert sign * (b.vr - b.vl) < 2.0  # these wheels never turn: the reference must not run away
    assert robot.state == ARMED


@needs_cc
def test_controller_setting_is_saved(robot):
    assert robot.app.command("set pad 1") == ["ok"]
    assert "error" in robot.app.command("set vdes 0.1")[0]
    assert "error" in robot.app.command("set pad 2")[0]
    assert robot.app.command("save") == ["ok, saved"]


# ------------------------------------------------------------------ standing up from the stabilizers


def rest(robot, deg):
    robot.X[:] = 0, 0, deg * DEG, 0
    robot.held = True
    return robot.run(3)


@needs_cc
@pytest.mark.parametrize("deg", [-15, -25, -32])
@pytest.mark.parametrize("ctl", [0, 1])
def test_stands_up_from_the_stabilizers(robot, deg, ctl):
    app = robot.app
    assert app.command("set up 1") == ["ok"] and app.command(f"set ctl {ctl}") == ["ok"]
    rest(robot, deg).press()
    beeps = 0
    for _ in range(10):
        assert robot.state == ARMING and not app.board.motors_on
        beeps += app.board.buzzer
        robot.run(0.1)
    assert beeps >= 2  # it warns first
    while robot.state == ARMING:
        robot.run(DT)
    robot.held = False
    far = 0
    for _ in range(80):
        robot.run(0.1)
        far = max(far, abs(robot.X[0]))
    assert robot.state == ARMED and abs(robot.X[2]) < 1 * DEG
    assert far < 0.5 and abs(robot.X[0]) < 0.1  # drives under the body, then comes back


@needs_cc
def test_does_not_stand_up_unless_enabled_still_and_in_range(robot):
    rest(robot, -25).press().run(3)
    assert robot.state == ARMING  # off by default: still waiting to be held upright
    robot.press()
    robot.app.command("set up 1")
    rest(robot, -60).press().run(3)
    assert robot.state == ARMING and not robot.app.board.motors_on
    robot.press()
    assert robot.state == IDLE


@needs_cc
def test_key_cancels_the_warning(robot):
    robot.app.command("set up 1")
    rest(robot, -25).press().run(0.5)
    robot.press().run(3)
    assert robot.state == IDLE and not robot.app.board.motors_on and not robot.app.board.buzzer


# ------------------------------------------------------------------ phone


def send(robot, line, seconds):
    """What the app does: repeat the command ten times a second."""
    for _ in range(round(seconds * 10)):
        robot.app.phone(line + "\n")
        robot.run(0.1)
    return robot


@needs_cc
def test_phone_starts_drives_and_stops(robot):
    app = robot.app
    assert app.command("set phone 1") == ["ok"]
    send(robot, "D0,0", 0.3)
    send(robot, "GO", 0.1)
    send(robot, "D0,0", 0.7)
    assert robot.state == ARMED
    robot.held = False
    send(robot, "D50,0", 4)
    assert robot.X[1] == pytest.approx(0.25, abs=0.05)
    app.phone_lines()
    send(robot, "D0,0", 4)
    assert abs(robot.X[1]) < 0.03
    b = app.board
    send(robot, "D0,100", 0.2)
    assert b.vr - b.vl > 0.5  # left: the right wheel runs ahead
    state, stop, battery, tilt, _ = map(int, app.phone_lines()[-1][1:].split(","))
    assert (state, stop, battery) == (ARMED, 0, 120) and abs(tilt) < 5
    send(robot, "STOP", 0.1)
    assert robot.state == IDLE and not b.motors_on


def push_axle_and_body(X, F, height):
    """Accelerations from a horizontal force ``F`` on the body ``height`` above the axle."""
    p, c = YAHBOOM, np.cos(X[2])
    m11 = 2 * p.Mw + 2 * p.Iw / p.r**2 + p.Mp + 2 * p.Jr / p.r**2
    m12 = -p.Mp * p.l * c + 2 * p.Jr / p.r
    m22 = p.Ip + p.Mp * p.l**2 + 2 * p.Jr
    return tuple(np.linalg.solve([[m11, m12], [m12, m22]], [F, -height * c * F]))


def wall(x_wall, height):
    """A stiff wall that stops the body ``height`` above the axle."""

    def push(X):
        depth = X[0] - height * np.sin(X[2]) - x_wall
        if depth <= 0:
            return 0.0, 0.0
        F = -max(0.0, 4000 * depth + 60 * (X[1] - height * np.cos(X[2]) * X[3]))
        return push_axle_and_body(X, F, height)

    return push


def carpet(force):
    """Rolling resistance in newtons."""
    return lambda X: push_axle_and_body(X, -force * np.tanh(X[1] / 0.02), 0.0)


def drive_by_phone(robot):
    robot.app.command("set phone 1")
    for line, seconds in (("D0,0", 0.3), ("GO", 0.1), ("D0,0", 0.7)):
        send(robot, line, seconds)
    robot.held = False
    return robot


@needs_cc
@pytest.mark.parametrize("height", [-0.02, 0.0, 0.1])
@pytest.mark.parametrize("speed", [40, 100])
def test_backs_off_from_a_wall(robot, height, speed):
    robot.push = wall(0.8, height)
    send(drive_by_phone(robot), f"D{speed},0", 9)
    assert robot.state == ARMED and robot.app.text.count("blocked: backing off") == 1
    assert 0.3 < robot.X[0] < 0.6 and abs(robot.X[2]) < 3 * DEG  # stands clear although the stick is held
    x0 = robot.X[0]
    send(robot, f"D{-speed},0", 2)
    assert robot.X[0] < x0 - 0.1  # the other way works at once
    send(robot, "D0,0", 2)
    x0 = robot.X[0]
    send(robot, "D40,0", 1.5)
    assert robot.X[0] > x0 + 0.05  # and forward again after letting go


@needs_cc
@pytest.mark.parametrize("drag,low,high", [(0, 0.38, 0.45), (0.29, 0.47, 0.53)])
def test_drag_setting_makes_up_for_rolling_resistance(robot, drag, low, high):
    robot.push = carpet(0.7)
    assert robot.app.command(f"set drag {drag}") == ["ok"]
    send(drive_by_phone(robot), "D100,0", 4)
    assert low < robot.X[1] < high
    send(robot, "D0,0", 4)
    assert abs(robot.X[1]) < 0.03


@needs_cc
@pytest.mark.parametrize("force", [0.0, 0.7, 1.0])  # 0.7 N matches the recorded drive of 2026-12-25
def test_free_driving_is_never_taken_for_a_wall(robot, force):
    robot.push = carpet(force)
    drive_by_phone(robot)
    for line in ("D100,0", "D0,0", "D100,0", "D0,0", "D-100,0", "D100,60", "D0,100", "D40,0", "D-40,-100", "D0,0"):
        send(robot, line, 3)
    assert robot.state == ARMED and not any("blocked" in t for t in robot.app.text)


@needs_cc
def test_losing_the_phone_stops_the_driving_not_the_balancing(robot):
    robot.app.command("set phone 1")
    arm(robot)
    send(robot, "D0,0", 1)
    send(robot, "D100,0", 3)
    assert robot.X[1] > 0.4
    robot.run(6)
    assert robot.state == ARMED and abs(robot.X[1]) < 0.03
    assert "phone lost" in robot.app.text


@needs_cc
@pytest.mark.parametrize("line", ["D100", "D101,0", "D-,0", "D,", "DD50,0", "D50,0,0", "GO GO", "D" + "9" * 60, "\xff\xfe", "OK+CONN"])
def test_garbled_phone_lines_do_nothing(robot, line):
    robot.app.command("set phone 1")
    send(robot, line, 0.5)
    assert robot.state == IDLE
    arm(robot)
    send(robot, line, 1)
    assert robot.state == ARMED and abs(robot.X[1]) < 0.05


@needs_cc
def test_phone_is_ignored_unless_enabled(robot):
    send(robot, "GO", 1)
    assert robot.state == IDLE and not robot.app.phone_lines()
