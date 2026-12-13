"""Smooth four-parameter time and scale transformation."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True, slots=True)
class ScheduleValues:
    s: np.ndarray
    c: np.ndarray
    ds: np.ndarray
    dc: np.ndarray
    dds: np.ndarray
    ddc: np.ndarray
    ddds: np.ndarray
    dddc: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    dalpha: np.ndarray
    dbeta: np.ndarray


@lru_cache
def _unit_legendre(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return (nodes + 1.0) / 2.0, weights / 2.0


def _polynomial(t, coefficients):
    a, b = coefficients
    return a * (2.0 * t - 1.0) + b * (6.0 * t * (t - 1.0) + 1.0)


def _density_derivatives(t, coefficients, normalizer):
    a, b = coefficients
    derivative = 2.0 * a + (12.0 * t - 6.0) * b
    density = np.exp(_polynomial(t, coefficients)) / normalizer
    return density, derivative * density, (12.0 * b + derivative**2) * density


class Schedule:
    """Evaluate the complementary integrated exponential quadratics of §4."""

    def __init__(self, theta, order=64):
        coefficients = np.asarray(theta, dtype=np.float64)
        if coefficients.shape != (4,) or not np.all(np.isfinite(coefficients)):
            raise ValueError("theta must contain four finite coefficients")
        if np.any(np.abs(coefficients) > 1):
            raise ValueError("theta lies outside the common [-1, 1]^4 box")

        self.theta = tuple(coefficients)
        self.order = order
        self._u, self._v = self.theta[:2], self.theta[2:]
        self._nodes, self._weights = _unit_legendre(order)
        self._zu = np.sum(self._weights * np.exp(_polynomial(self._nodes, self._u)))
        self._zv = np.sum(self._weights * np.exp(_polynomial(self._nodes, self._v)))

    def evaluate(self, t):
        """Return values and analytic time derivatives on the closed unit interval."""
        time = np.asarray(t, dtype=np.float64)
        if not np.all((time >= 0) & (time <= 1)):
            raise ValueError("schedule time must be in [0, 1]")

        if self.theta == (0.0, 0.0, 0.0, 0.0):
            zeros, ones = np.zeros_like(time), np.ones_like(time)
            return ScheduleValues(
                time, ones, ones, zeros, zeros, zeros, zeros, zeros,
                1.0 - time, time, -ones, ones,
            )

        beta = self._integral(0.0, time, self._v) / self._zv
        dbeta, ddbeta, dddbeta = _density_derivatives(time, self._v, self._zv)
        beta = np.where(time == 1.0, 1.0, beta)

        if self._u == self._v:
            zeros, ones = np.zeros_like(time), np.ones_like(time)
            return ScheduleValues(
                beta, ones, dbeta, zeros, ddbeta, zeros, dddbeta, zeros,
                1.0 - beta, beta, -dbeta, dbeta,
            )

        # Integrate the complement directly; this retains small values near t=1.
        alpha = self._integral(time, 1.0, self._u) / self._zu
        alpha = np.where(time == 0.0, 1.0, alpha)
        du, ddu, dddu = _density_derivatives(time, self._u, self._zu)
        c = alpha + beta
        dc, ddc, dddc = dbeta - du, ddbeta - ddu, dddbeta - dddu
        s = beta / c
        ds = (alpha * dbeta + beta * du) / c**2
        dds = (ddbeta - 2.0 * dc * ds - ddc * s) / c
        ddds = (dddbeta - 3.0 * dc * dds - 3.0 * ddc * ds - dddc * s) / c
        return ScheduleValues(s, c, ds, dc, dds, ddc, ddds, dddc, alpha, beta, -du, dbeta)

    def _integral(self, left, right, coefficients):
        width = np.asarray(right - left)
        nodes = np.asarray(left)[..., None] + width[..., None] * self._nodes
        integrand = np.exp(_polynomial(nodes, coefficients)) * self._weights
        return width * np.sum(integrand, axis=-1)
