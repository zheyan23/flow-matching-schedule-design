"""Next-order Euler endpoint error for the fixed two-component GMM."""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from flow_schedule.gmm import _sech_squared, variance
from flow_schedule.objectives import _positive_count


@dataclass(frozen=True)
class SecondResult:
    endpoint: np.ndarray
    w: np.ndarray
    q: np.ndarray
    nfe: int


class _FlowTerms(NamedTuple):
    velocity: np.ndarray
    jacobian: np.ndarray
    acceleration: np.ndarray
    jacobian_rate: np.ndarray
    jerk: np.ndarray
    hessian_diagonal: np.ndarray


def _base_terms(model, s, y):
    """Material derivatives of the base field and its spatial Jacobian."""
    v, jacobian, a = model.velocity_jacobian_acceleration(s, y)
    linear, residual, slope, eta = model._terms(s, y)
    tanh = np.tanh(eta)
    sech2 = _sech_squared(eta)
    var = variance(s)
    dvar = 4 * s - 2
    dlinear = (2 - linear * dvar) / var
    ddlinear = (-2 * dlinear * dvar - 4 * linear) / var
    amplitude = residual * model.rho
    frequency = slope * model.rho
    damplitude = (-model.rho - amplitude * dvar) / var
    dfrequency = (model.rho - frequency * dvar) / var
    ddamplitude = (-2 * damplitude * dvar - 4 * amplitude) / var
    ddfrequency = (-2 * dfrequency * dvar - 4 * frequency) / var

    # These are derivatives along a solution y(s), rather than at fixed y.
    eta_rate = dfrequency * y[..., 0] + frequency * v[..., 0]
    eta_acceleration = ddfrequency * y[..., 0] + 2 * dfrequency * v[..., 0] + frequency * a[..., 0]
    tanh_rate = sech2 * eta_rate
    tanh_acceleration = sech2 * (eta_acceleration - 2 * tanh * eta_rate**2)

    jerk = ddlinear * y + 2 * dlinear * v + linear * a
    jerk[..., 0] += ddamplitude * tanh + 2 * damplitude * tanh_rate + amplitude * tanh_acceleration

    jacobian_rate = np.full_like(jacobian, dlinear)
    jacobian_rate[..., 0] += sech2 * (
        damplitude * frequency + amplitude * dfrequency
        - 2 * amplitude * frequency * tanh * eta_rate
    )
    hessian_diagonal = np.zeros_like(jacobian)
    hessian_diagonal[..., 0] = -2 * amplitude * frequency**2 * sech2 * tanh
    return _FlowTerms(v, jacobian, a, jacobian_rate, jerk, hessian_diagonal)


def _transformed_terms(model, points, x, index=Ellipsis):
    """Transform the base material derivatives for X(t)=c(t)Y(s(t))."""
    c, dc, ddc, dddc = (value[index] for value in (points.c, points.dc, points.ddc, points.dddc))
    s, ds, dds, ddds = (value[index] for value in (points.s, points.ds, points.dds, points.ddds))
    y = x / c
    base = _base_terms(model, s, y)
    rate = dc / c
    velocity = rate * x + c * ds * base.velocity
    jacobian = rate + ds * base.jacobian
    acceleration = ddc * y + (2 * dc * ds + c * dds) * base.velocity + c * ds**2 * base.acceleration
    jacobian_rate = ddc / c - rate**2 + dds * base.jacobian + ds**2 * base.jacobian_rate
    jerk = (
        dddc * y
        + (3 * ddc * ds + 3 * dc * dds + c * ddds) * base.velocity
        + (3 * dc * ds**2 + 3 * c * ds * dds) * base.acceleration
        + c * ds**3 * base.jerk
    )
    return _FlowTerms(velocity, jacobian, acceleration, jacobian_rate, jerk, (ds / c) * base.hessian_diagonal)


def _integrate(z, steps, flow_terms):
    """Apply the leading solver's fixed-step RK4 scheme to (X,w,q)."""
    x = np.asarray(z, dtype=np.float64)
    state = np.stack((x, np.zeros_like(x), np.zeros_like(x)))
    h = 1.0 / steps

    def rhs(index, augmented):
        x, w, q = augmented
        v, a_diag, a, a_diag_rate, b, hess = flow_terms(index, x)
        w_rate = a_diag * w + a
        # A and the two independent coordinate Hessians act diagonally.
        q_rate = (
            a_diag * q + hess * w**2 / 8
            + ((a_diag_rate + a_diag**2) * w + a_diag * a) / 4 + b / 12
        )
        return np.stack((v, w_rate, q_rate))

    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(0, 2 * steps, 2):
            k1 = rhs(i, state)
            k2 = rhs(i + 1, state + (h / 2) * k1)
            k3 = rhs(i + 1, state + (h / 2) * k2)
            k4 = rhs(i + 2, state + h * k3)
            state += (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return SecondResult(*state, nfe=4 * steps)


def second(model, schedule, z, steps=512):
    """Compute the coupled endpoint, w(1), and next-order coefficient q(1)."""
    _positive_count(steps)
    time = np.arange(2 * steps + 1, dtype=np.float64) / (2 * steps)
    points = schedule.evaluate(time)

    def flow_terms(index, x):
        return _transformed_terms(model, points, x, index)

    return _integrate(z, steps, flow_terms)


def second_per_sample(w, q, n_steps):
    """Squared two-term prediction, including the partial fourth-order q norm."""
    _positive_count(n_steps)
    prediction = -w / (2 * n_steps) + q / n_steps**2
    return np.sum(prediction**2, axis=-1)
