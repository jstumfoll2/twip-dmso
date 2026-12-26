"""The Yahboom SBR-STM32 self-balancing robot: parameters, Yahboom's own plant model,
and the map between that model and ours.

Sources (Yahboom's public course material, read 2026-12-26):

* ``parameter_LQR.m`` ("7.LQR" course, Matlab folder): masses, lengths and the
  linear model its LQR gains come from.
* ``app_control.c`` / ``app_motor.c`` (same course, STM32 code): the control law that
  actually runs, with its unit conversions.
* ``09.Mathematical model``: the derivation.

Conventions.  Yahboom's state is ``[x, xdot, theta_P, theta_P_dot, delta, delta_dot]``
with the tilt ``theta_P`` positive *forward* and the input the acceleration each
wheel's motor torque would give the bare wheel, ``u = r T / I_w``.  Ours is
``[x, xdot, theta, thetadot]`` with ``theta`` positive *backward* and the input the
motor voltage.  So ``theta = -theta_P`` and ``T = km (V - ke w_rel) / R``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .actuators import ActuatorConfig
from .control import lqr
from .dynamics import linear_model
from .params import RobotParams
from .sensors import SensorConfig

GEAR_RATIO = 30
ENCODER_LINES = 11
COUNTS_PER_REV = 4 * ENCODER_LINES * GEAR_RATIO  # 1320, quadrature
PWM_PERIOD = 2880  # timer counts at 72 MHz: 25 kHz
SIGN_FLIP = np.diag([1.0, 1.0, -1.0, -1.0])  # theta = -theta_P

# MD520Z30_12V gear motor, from the shop listing: 12 V, 333 rpm no-load,
# 4.8 kg cm and 3 A at stall.  The no-load current is not published (0.15 A assumed).
MOTOR_R = 12.0 / 3.0
MOTOR_KM = 4.8 * 9.80665e-2 / 3.0
MOTOR_KE = (12.0 - MOTOR_R * 0.15) / (333 * 2 * math.pi / 60)

# Rotor inertia seen at the wheel, per motor.  Not published: 6e-4 kg m^2 is what a rotor
# of about 25 g and 7.5 mm radius gives through 30:1.  It is as large as the whole
# robot's translational inertia at the wheel (M r^2 / 2 per motor), so it matters, and
# assuming too much is safer than too little (see docs/yahboom/MODEL_COMPARISON.md).
MOTOR_JR = 6e-4


@dataclass(frozen=True)
class YahboomConstants:
    """The numbers at the top of ``parameter_LQR.m``."""

    m: float = 0.035  # kg, one wheel
    r: float = 0.0672 / 2  # m
    M_total: float = 1.000  # kg, whole robot
    height: float = 0.0766  # m, body height above the base plate
    half_length: float = 0.0575  # m, "half the length of the base plate"
    d: float = 0.1612  # m, track
    g: float = 9.8

    @property
    def inertia(self) -> float:
        return 0.5 * self.m * self.r**2

    @property
    def M(self) -> float:
        return self.M_total - 2 * self.m

    @property
    def L(self) -> float:
        return 0.5 * self.height

    @property
    def J(self) -> float:
        """Body pitch (and yaw) inertia as Yahboom computes it.  The slab formula needs
        the full plate length, but Yahboom inserts the half length."""
        return self.M / 12 * (self.height**2 + self.half_length**2)

    @property
    def J_full_length(self) -> float:
        """The same slab with its full length: about twice Yahboom's value."""
        return self.M / 12 * (self.height**2 + (2 * self.half_length) ** 2)


CONSTANTS = YahboomConstants()

# Gains compiled into app_control.c, order [x, xdot, theta_P, theta_P_dot, yaw, yaw rate]
FIRMWARE_K = np.array([-62.0484, -73.3232, -361.4617, -35.9024, 15.8114, 15.8114])
LQR_Q = np.diag([7700.0, 0.0, 0.0, 1600.0, 500.0, 0.0])
FIRMWARE_DT = 0.005
FIRMWARE_RATIO = 2400.0  # Ratio_accel: PWM counts per m/s of commanded wheel speed
FIRMWARE_DEADBAND = 1300  # MOTOR_IGNORE_PULSE: counts added to every nonzero command
FIRMWARE_COUNTS_PER_REV = 1560  # used in the state x; the 11-line encoder gives 1320


def yahboom_linear_model(c: YahboomConstants = CONSTANTS) -> tuple[np.ndarray, np.ndarray]:
    """``A`` (6x6) and ``B`` (6x2) of ``parameter_LQR.m`` in Yahboom's convention, with
    the inputs ``u_L, u_R`` in m/s^2 (``u = r T / I_w``)."""
    m, r, M, L, J, g, d, iw = c.m, c.r, c.M, c.L, c.J, c.g, c.d, c.inertia
    wheels = 2 * m + 2 * iw / r**2
    Q = J * M + (J + M * L**2) * wheels
    A = np.zeros((6, 6))
    A[0, 1] = A[2, 3] = A[4, 5] = 1.0
    A[1, 2] = -(M**2) * L**2 * g / Q
    A[3, 2] = M * L * g * (M + wheels) / Q
    B = np.zeros((6, 2))
    B[1] = (J + M * L**2 + M * L * r) / (Q * r)
    B[3] = -(M * L / r + M + wheels) / Q
    b6 = 1 / (r * (m * d + iw * d / r**2 + 2 * J / d))
    B[5] = [b6, -b6]
    return A, B * iw / r


def yahboom_lqr(c: YahboomConstants = CONSTANTS) -> np.ndarray:
    """Yahboom's continuous LQR gain (2x6)."""
    A, B = yahboom_linear_model(c)
    return lqr(A, B, LQR_Q, np.eye(2))


def params_from_yahboom(c: YahboomConstants = CONSTANTS, **overrides) -> RobotParams:
    """Yahboom's masses and lengths in our parameter set, with the listing's motor."""
    values = dict(
        Mp=c.M, Mw=c.m, r=c.r, Ip=c.J, Iz=c.J, Iw=c.inertia, g=c.g, l=c.L, d=c.d / 2,
        km=MOTOR_KM, ke=MOTOR_KE, R=MOTOR_R,
    )
    values.update(overrides)
    return RobotParams(**values)


YAHBOOM_PUBLISHED = params_from_yahboom()  # exactly Yahboom's numbers
#: Design model for this robot until Stage 0 measures it: Yahboom's masses and CG height,
#: the slab inertia with its full length, the rotor inertia, and g = 9.81.
YAHBOOM = params_from_yahboom(Ip=CONSTANTS.J_full_length, Iz=CONSTANTS.J_full_length, g=9.81, Jr=MOTOR_JR)

# Design choices for our firmware
DT = 0.005  # s
ALPHA = 0.995  # complementary filter: the thesis's 0.99 at 10 ms has the same 1 s time constant
# Thesis weights with the position weight raised from 100 to 4000, so that a tilt-sensor
# offset of 2 deg moves the robot 0.3 m instead of 0.5+ m before it settles.
DESIGN_Q = np.diag([4000.0, 50.0, 1e-4, 1e-4])
DESIGN_R = 1000.0


def torque_form(p: RobotParams, back_emf: str = "relative") -> tuple[np.ndarray, np.ndarray]:
    """Our linear model with the motor replaced by its torque: input = torque per wheel,
    no back-EMF.  This is the part of the model that Yahboom's equations describe."""
    return linear_model(replace(p, km=1.0, ke=0.0, R=1.0, b=0.0, Jr=0.0), back_emf)


def yahboom_in_our_convention(c: YahboomConstants = CONSTANTS) -> tuple[np.ndarray, np.ndarray]:
    """Yahboom's planar model with ``theta`` positive backward and torque per wheel as input."""
    A, B = yahboom_linear_model(c)
    S = SIGN_FLIP
    b = B[:4].sum(axis=1, keepdims=True) * c.r / c.inertia  # same torque on both wheels
    return S @ A[:4, :4] @ S, S @ b


def firmware_voltage_gain(v_battery: float = 12.0) -> tuple[np.ndarray, float]:
    """Yahboom's running law as motor voltage in our convention, ``V = -K x``.

    The firmware commands ``pwm = 2400 (xdot + a dt)`` with ``a = -K_fw x``.
    Returns ``K`` for ``[x, xdot, theta, thetadot]`` (V per unit) and the offset in volts
    that ``PWM_Ignore`` adds in the direction of every nonzero command.
    """
    volts = v_battery / PWM_PERIOD
    K = FIRMWARE_RATIO * volts * FIRMWARE_DT * FIRMWARE_K[:4] @ SIGN_FLIP
    K[1] -= FIRMWARE_RATIO * volts
    return K, FIRMWARE_DEADBAND * volts


def sensor_config(p: RobotParams = YAHBOOM, **overrides) -> SensorConfig:
    """MPU6050 at +-2 g and +-500 deg/s, 1320-count encoders averaged over two wheels.

    Averaging two wheels halves the position step.  Noise is the MPU6050 data sheet's
    400 ug/rtHz and 0.005 deg/s/rtHz over the 94 Hz filter; the board height is a guess.
    """
    cpr = 2 * COUNTS_PER_REV
    values = dict(
        imu_height=0.03, counts_per_rev=cpr, meters_per_count=2 * math.pi * p.r / cpr,
        gyro_white_std=0.06, gyro_bias_std=0.05, gyro_bias_tau=500.0, gyro_lsb=1 / 65.5,
        accel_white_std=0.005, accel_bias_std=0.002, accel_bias_tau=500.0,
    )
    values.update(overrides)
    return SensorConfig(**values)


def actuator_config(v_limit: float = 10.0, v_battery: float = 12.0, **overrides) -> ActuatorConfig:
    return ActuatorConfig(v_limit=v_limit, counts_per_volt=PWM_PERIOD / v_battery, **overrides)
