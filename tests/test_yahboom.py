"""Yahboom's published model against ours."""

from dataclasses import replace

import numpy as np
import pytest

from twip.dynamics import accelerations, linear_model
from twip.yahboom import (
    FIRMWARE_K,
    YAHBOOM,
    YAHBOOM_PUBLISHED,
    firmware_voltage_gain,
    torque_form,
    yahboom_in_our_convention,
    yahboom_lqr,
)


def test_reproduces_gains_in_yahboom_firmware():
    K = yahboom_lqr()
    np.testing.assert_allclose(K[0, :5], FIRMWARE_K[:5], atol=6e-5)
    # The firmware enters the yaw gain in the yaw-rate slot too; the design gives 3.95.
    assert K[0, 5] == pytest.approx(3.9517, abs=1e-3)


def test_yahboom_plant_equals_ours_with_torque_input():
    A, B = torque_form(YAHBOOM_PUBLISHED)
    Ay, By = yahboom_in_our_convention()
    np.testing.assert_allclose(Ay, A, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(By, B, rtol=1e-12, atol=1e-12)


def test_yahboom_contradicts_the_reversed_reaction_sign():
    _, By = yahboom_in_our_convention()
    _, B = torque_form(YAHBOOM_PUBLISHED, "rev8")
    assert abs(B[1, 0] / By[1, 0] - 1) > 0.5


def test_yahboom_firmware_law_has_the_signs_of_ours():
    K, offset = firmware_voltage_gain()
    np.testing.assert_array_equal(np.sign(K), [-1, -1, 1, 1])
    assert offset == pytest.approx(5.417, abs=1e-3)


def test_rotor_inertia_linearization_and_zero_default():
    assert YAHBOOM_PUBLISHED.Jr == 0
    for coupling in ("relative", "xdot", "rev8"):
        A, B = linear_model(YAHBOOM, coupling)
        h = 1e-6

        def f(X, v=0.0):
            return np.array(accelerations(X, v, YAHBOOM, coupling))

        J = np.array([(f(h * e) - f(-h * e)) / (2 * h) for e in np.eye(4)]).T
        np.testing.assert_allclose(A[[1, 3]], J, atol=1e-5 * abs(A).max())
        np.testing.assert_allclose(B[[1, 3], 0], (f(np.zeros(4), h) - f(np.zeros(4), -h)) / (2 * h), rtol=1e-6)


def test_rotor_inertia_from_energy():
    """Motor power equals the rate of kinetic plus potential energy, rotors included."""
    p = replace(YAHBOOM, ke=0.0)
    X, v = np.array([0.0, 0.4, 0.3, -1.1]), 2.0

    def energy(X):
        _, xd, th, thd = X
        w = xd / p.r + thd
        body = 0.5 * p.Mp * ((xd - p.l * np.cos(th) * thd) ** 2 + (p.l * np.sin(th) * thd) ** 2)
        wheels = p.Mw * xd**2 + p.Iw * (xd / p.r) ** 2
        return body + 0.5 * p.Ip * thd**2 + wheels + p.Jr * w**2 + p.Mp * p.g * p.l * np.cos(th)

    xdd, thdd = accelerations(X, v, p)
    dX, h = np.array([X[1], xdd, X[3], thdd]), 1e-6
    rate = (energy(X + h * dX) - energy(X - h * dX)) / (2 * h)
    assert rate == pytest.approx(2 * p.km / p.R * v * (X[1] / p.r + X[3]), rel=1e-6)
