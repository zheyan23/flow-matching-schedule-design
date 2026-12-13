"""Euler sampling and offline schedule objectives for the two-component GMM."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import logsumexp, roots_legendre


@dataclass(frozen=True)
class EulerResult:
    endpoint: np.ndarray
    nfe: int
    max_norm: np.ndarray
    nonfinite: np.ndarray


@dataclass(frozen=True)
class LeadingResult:
    endpoint: np.ndarray
    w: np.ndarray
    nfe: int

    @property
    def per_sample(self):
        return np.sum(self.w**2, axis=-1)

    @property
    def value(self):
        return float(self.per_sample.mean())


@dataclass(frozen=True)
class LipResult:
    value: float
    per_sample: np.ndarray


@dataclass(frozen=True)
class BoundResult:
    value: float
    acceleration_squared: np.ndarray
    time: np.ndarray
    amplification: np.ndarray


def _positive_count(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 1
    ):
        raise ValueError("A step or quadrature count must be a positive integer.")


def euler(model, schedule, z, n_steps):
    """Use the left endpoints of exactly N subintervals of [0, 1]."""
    _positive_count(n_steps)
    x = np.asarray(z, dtype=np.float64)
    points = schedule.evaluate(np.arange(n_steps, dtype=np.float64) / n_steps)
    scale_rate = points.dc / points.c
    velocity_weight = points.c * points.ds
    nfe = 0
    max_norm = np.hypot.reduce(x, axis=-1)
    nonfinite = ~np.isfinite(x).all(axis=-1)
    with np.errstate(over="ignore", invalid="ignore"):
        for s, c, rate, weight in zip(points.s, points.c, scale_rate, velocity_weight):
            drift = rate * x + weight * model.velocity(s, x / c)
            nfe += 1
            x = x + drift / n_steps
            max_norm = np.fmax(max_norm, np.hypot.reduce(x, axis=-1))
            nonfinite |= ~np.isfinite(x).all(axis=-1)
    return EulerResult(x, nfe, max_norm, nonfinite)


def _acceleration_weights(point):
    return point.ddc, 2 * point.dc * point.ds + point.c * point.dds, point.c * point.ds**2


def transformed_acceleration(model, point, x):
    """Return X'' at a state x with a scalar schedule evaluation point."""
    y = np.asarray(x, dtype=np.float64) / point.c
    v, _, a_base = model.velocity_jacobian_acceleration(point.s, y)
    cy, cv, ca = _acceleration_weights(point)
    return cy * y + cv * v + ca * a_base


def leading(model, schedule, z, steps=512):
    """Integrate the coupled X, w dynamics using fixed-step classical RK4."""
    _positive_count(steps)
    x = np.asarray(z, dtype=np.float64)
    w = np.zeros_like(x)
    time = np.arange(2 * steps + 1, dtype=np.float64) / (2 * steps)
    points = schedule.evaluate(time)
    rate = points.dc / points.c
    velocity_weight = points.c * points.ds
    cy, cv, ca = _acceleration_weights(points)
    h = 1.0 / steps

    def rhs(index, x_stage, w_stage):
        y = x_stage / points.c[index]
        v, a_diag, a_base = model.velocity_jacobian_acceleration(points.s[index], y)
        acceleration = cy[index] * y + cv[index] * v + ca[index] * a_base
        dx = rate[index] * x_stage + velocity_weight[index] * v
        dw = (rate[index] + points.ds[index] * a_diag) * w_stage + acceleration
        return dx, dw

    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(0, 2 * steps, 2):
            k1x, k1w = rhs(i, x, w)
            k2x, k2w = rhs(i + 1, x + (h / 2) * k1x, w + (h / 2) * k1w)
            k3x, k3w = rhs(i + 1, x + (h / 2) * k2x, w + (h / 2) * k2w)
            k4x, k4w = rhs(i + 2, x + h * k3x, w + h * k3w)
            x = x + (h / 6) * (k1x + 2 * k2x + 2 * k3x + k4x)
            w = w + (h / 6) * (k1w + 2 * k2w + 2 * k3w + k4w)
    return LeadingResult(x, w, 4 * steps)


@lru_cache
def _gauss_legendre(nodes):
    _positive_count(nodes)
    t, weights = roots_legendre(nodes)
    return (t + 1) / 2, weights / 2


def _marginal_base_states(model, s, eta, component):
    eta = np.asarray(eta, dtype=np.float64)
    component = np.asarray(component, dtype=np.float64)
    if component.ndim != 1 or not len(component) or eta.shape != (len(component), 2):
        raise ValueError("Expected nonempty marginal draws eta (M,2), component (M,).")
    scale = np.sqrt((1 - s)**2 + s**2)
    y = scale[:, None, None] * eta[None, :, :]
    y[..., 0] += model.rho * s[:, None] * component[None, :]
    return y


def lip(model, schedule, eta, component, nodes=128):
    """Integrate the expected squared Jacobian spectral norm over one-time marginals."""
    t, weights = _gauss_legendre(nodes)
    point = schedule.evaluate(t)
    y = _marginal_base_states(model, point.s, eta, component)
    a_base = model.jacobian_diagonal(point.s[:, None], y)
    diagonal = (point.dc / point.c)[:, None, None] + point.ds[:, None, None] * a_base
    norm_squared = np.max(np.abs(diagonal), axis=-1)**2
    per_sample = np.sum(weights[:, None] * norm_squared, axis=0)
    return LipResult(float(per_sample.mean()), per_sample)


def global_jacobian_norm(model, point):
    """Exact spatial supremum over the two eigenvalue interval endpoints."""
    base_perp, base_span = model.jacobian_limits(point.s)
    lower = point.dc / point.c + point.ds * base_perp
    upper = lower + point.ds * base_span
    return np.maximum(np.abs(lower), np.abs(upper))


def bound_from_samples(acceleration_squared, time, amplification):
    """Apply §6.7 trapezoidal rules to an (optionally resampled) marginal array."""
    dt = np.diff(time)
    intervals = dt * (amplification[:-1] + amplification[1:]) / 2
    remaining = np.concatenate((np.cumsum(intervals[::-1])[::-1], [0.0]))
    weights = (np.concatenate(([0.0], dt)) + np.concatenate((dt, [0.0]))) / 2
    mean_squared = np.mean(acceleration_squared, axis=1)
    with np.errstate(divide="ignore", over="ignore"):
        log_terms = np.log(weights) + remaining + 0.5 * np.log(mean_squared)
        return float(np.exp(logsumexp(log_terms)))


def bound(model, schedule, eta, component, steps=512):
    """Integrate the amplification-weighted RMS acceleration surrogate."""
    _positive_count(steps)
    time = np.arange(steps + 1, dtype=np.float64) / steps
    point = schedule.evaluate(time)
    y = _marginal_base_states(model, point.s, eta, component)
    velocity, _, acceleration = model.velocity_jacobian_acceleration(point.s[:, None], y)
    cy, cv, ca = _acceleration_weights(point)
    transformed = cy[:, None, None] * y + cv[:, None, None] * velocity + ca[:, None, None] * acceleration
    acceleration_squared = np.sum(transformed**2, axis=-1)
    amplification = global_jacobian_norm(model, point)
    value = bound_from_samples(acceleration_squared, time, amplification)
    return BoundResult(value, acceleration_squared, time, amplification)

