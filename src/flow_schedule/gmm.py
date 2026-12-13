"""Exact linear-interpolation velocity and references for the two-mode GMM."""

from dataclasses import dataclass, field
from decimal import Decimal, localcontext

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize.elementwise import find_root
from scipy.special import log_ndtr, ndtr


def variance(s):
    return (1.0 - s) ** 2 + s**2


def _coefficients(s):
    time = np.asarray(s, dtype=np.float64)
    q = variance(time)
    return (2.0 * time - 1.0) / q, (1.0 - time) / q, time / q


def _sech_squared(eta):
    small = np.exp(-2.0 * np.abs(eta))
    return 4.0 * small / (1.0 + small) ** 2


def _state(y):
    state = np.asarray(y, dtype=np.float64)
    if state.shape[-1:] != (2,):
        raise ValueError("GMM state must have two coordinates on its final axis")
    return state


def _centered_probability(z, p):
    """Compute Phi(z) - (1-p) accurately in the narrow CDF valley regime."""
    with localcontext() as ctx:
        ctx.prec = 52
        normalizer = Decimal("0.398942280401432677939946059934381868475858631164934658")
        z_decimal = Decimal.from_float(float(z))
        term = z_decimal
        integral = term
        for k in range(1, 256):
            term *= -z_decimal * z_decimal / (2 * k)
            updated = integral + term / (2 * k + 1)
            if updated == integral:
                break
            integral = updated
        return float(Decimal.from_float(float(p)) - Decimal("0.5") + normalizer * integral)


@dataclass(frozen=True, slots=True)
class GMM:
    """Target p N((rho,0),I) + (1-p) N((-rho,0),I) with standard-normal source."""

    p: float = 0.3
    rho: float = 3.0
    _gamma: float = field(init=False, repr=False)

    def __post_init__(self):
        if not 0 < self.p < 1 or not (np.isfinite(self.rho) and self.rho > 0):
            raise ValueError("GMM requires 0 < p < 1 and positive finite rho")
        object.__setattr__(self, "_gamma", 0.5 * (np.log(self.p) - np.log1p(-self.p)))

    def target_samples(self, rng, n):
        samples = rng.normal(size=(n, 2))
        samples[:, 0] += self.rho * np.where(rng.random(n) < self.p, 1.0, -1.0)
        return samples

    def _terms(self, s, y):
        linear, residual, slope = _coefficients(s)
        eta = self._gamma + slope * self.rho * y[..., 0]
        return linear, residual, slope, eta

    def velocity(self, s, y):
        y = _state(y)
        linear, residual, _, eta = self._terms(s, y)
        return np.stack(
            (linear * y[..., 0] + residual * self.rho * np.tanh(eta), linear * y[..., 1]),
            axis=-1,
        )

    def jacobian_limits(self, s):
        """Base transverse eigenvalue and nonnegative maximal longitudinal increment."""
        linear, residual, slope = _coefficients(s)
        return linear, residual * slope * self.rho**2

    def jacobian_diagonal(self, s, y):
        y = _state(y)
        linear, residual, slope, eta = self._terms(s, y)
        parallel = linear + residual * slope * self.rho**2 * _sech_squared(eta)
        return np.stack((parallel, np.broadcast_to(linear, parallel.shape)), axis=-1)

    def hessian_action(self, s, y, d1, d2):
        y, d1, d2 = map(_state, (y, d1, d2))
        _, residual, slope, eta = self._terms(s, y)
        parallel = (
            -2.0 * residual * slope**2 * self.rho**3 * _sech_squared(eta)
            * np.tanh(eta) * d1[..., 0] * d2[..., 0]
        )
        return np.stack((parallel, np.zeros_like(parallel)), axis=-1)

    def _time_derivative(self, s, y, linear, residual, slope, tanh, sech2):
        q = variance(s)
        dq = 4.0 * s - 2.0
        dlinear = (2.0 - linear * dq) / q
        dresidual = (-1.0 - residual * dq) / q
        dslope = (1.0 - slope * dq) / q
        parallel = (
            dlinear * y[..., 0] + dresidual * self.rho * tanh
            + residual * self.rho**2 * sech2 * dslope * y[..., 0]
        )
        return np.stack((parallel, dlinear * y[..., 1]), axis=-1)

    def time_derivative(self, s, y):
        s, y = np.asarray(s, dtype=np.float64), _state(y)
        linear, residual, slope, eta = self._terms(s, y)
        return self._time_derivative(s, y, linear, residual, slope, np.tanh(eta), _sech_squared(eta))

    def velocity_jacobian_acceleration(self, s, y):
        """Return the velocity, diagonal spatial Jacobian, and material derivative."""
        s, y = np.asarray(s, dtype=np.float64), _state(y)
        linear, residual, slope, eta = self._terms(s, y)
        tanh, sech2 = np.tanh(eta), _sech_squared(eta)
        velocity = np.stack(
            (linear * y[..., 0] + residual * self.rho * tanh, linear * y[..., 1]), axis=-1
        )
        parallel = linear + residual * slope * self.rho**2 * sech2
        jacobian = np.stack((parallel, np.broadcast_to(linear, parallel.shape)), axis=-1)
        partial_time = self._time_derivative(s, y, linear, residual, slope, tanh, sech2)
        return velocity, jacobian, partial_time + jacobian * velocity

    def quantile(self, s, z, *, xtol=1e-12, rtol=1e-12):
        """Independent coordinatewise quantile solution at one scalar base time."""
        initial = _state(z)
        s = float(s)
        if not 0 <= s <= 1 or not np.all(np.isfinite(initial)):
            raise ValueError("quantile reference requires finite source samples and time in [0, 1]")
        if s == 0 or initial.size == 0:
            return initial.copy()

        shift = s * self.rho
        sigma = np.sqrt(variance(s))
        z1 = initial[..., 0]
        right_tail = z1 > 0
        target_log = log_ndtr(-np.abs(z1))
        log_plus = np.log(self.p)
        log_minus = np.log1p(-self.p)
        centered = np.asarray((self.p - 0.5) + (ndtr(z1) - 0.5))
        use_centered = (shift / sigma >= 4.0) & (np.abs(centered) < 1e-6) & (np.abs(z1) <= 8.0)
        if np.any(use_centered):
            centered[use_centered] = [
                _centered_probability(value, self.p) for value in np.atleast_1d(z1[use_centered])
            ]

        def residual(y, target, upper, use_valley, delta):
            plus = (y - shift) / sigma
            minus = (y + shift) / sigma
            sign = np.where(upper, -1.0, 1.0)
            log_probability = np.logaddexp(log_plus + log_ndtr(sign * plus),
                                           log_minus + log_ndtr(sign * minus))
            log_residual = sign * (log_probability - target)
            centered_residual = self.p * ndtr(plus) - (1.0 - self.p) * ndtr(-minus) - delta
            return np.where(use_valley, centered_residual, log_residual)

        args = target_log, right_tail, use_centered, centered
        left, right = sigma * z1 - shift, sigma * z1 + shift
        padding = np.maximum(xtol, 4.0 * np.spacing(np.abs(sigma * z1) + shift))
        for _ in range(12):
            bad_left = residual(left, *args) >= 0.0
            bad_right = residual(right, *args) <= 0.0
            if not np.any(bad_left | bad_right):
                break
            left = np.where(bad_left, left - padding, left)
            right = np.where(bad_right, right + padding, right)
            padding *= 2.0
        result = find_root(residual, (left, right), args=args,
                           tolerances={"xatol": xtol, "xrtol": rtol, "fatol": 0.0, "frtol": 0.0})
        if not np.all(result.success):
            indices = np.flatnonzero(~result.success)
            raise RuntimeError(f"GMM quantile root failed at base time {s}, flat sample indices {indices.tolist()}")
        return np.stack((result.x, sigma * initial[..., 1]), axis=-1)

    def ode_reference(self, z, times=(1.0,), *, rtol=2e-12, atol=2e-13, max_step=0.05, chunk_size=128):
        """Integrate the base ODE with SciPy DOP853 and return time-major states."""
        initial = _state(z)
        flat = initial.reshape(-1, 2)
        grid = np.atleast_1d(np.asarray(times, dtype=np.float64))
        if (grid.ndim != 1 or grid.size == 0 or not np.all((grid >= 0) & (grid <= 1))
                or not np.all(np.diff(grid) > 0)):
            raise ValueError("reference times must be strictly increasing in [0, 1]")
        if not np.all(np.isfinite(flat)):
            raise ValueError("reference initial states must be finite")
        if grid[-1] == 0:
            return initial[None].copy()

        def rhs(time, state):
            return self.velocity(time, state.reshape(-1, 2)).ravel()

        values = np.empty((len(grid), len(flat), 2), dtype=np.float64)
        for start in range(0, len(flat), chunk_size):
            stop = min(start + chunk_size, len(flat))
            solution = solve_ivp(
                rhs, (0.0, grid[-1]), flat[start:stop].ravel(), t_eval=grid, method="DOP853",
                rtol=rtol, atol=atol, max_step=max_step,
            )
            if not solution.success:
                raise RuntimeError(f"DOP853 reference failed at samples {start}:{stop}: {solution.message}")
            values[:, start:stop] = solution.y.T.reshape(len(grid), stop - start, 2)
        return values.reshape((len(grid),) + initial.shape)


def transformed_velocity(model, point, x):
    """Evaluate the schedule-transformed velocity at one or broadcastable points."""
    x = _state(x)
    scale = np.asarray(point.c)[..., None]
    y = x / scale
    velocity = model.velocity(point.s, y)
    return np.asarray(point.dc)[..., None] * y + scale * np.asarray(point.ds)[..., None] * velocity


def transformed_jacobian_diagonal(model, point, x):
    """Return the diagonal of the state Jacobian in transformed coordinates."""
    scale = np.asarray(point.c)[..., None]
    base = model.jacobian_diagonal(point.s, _state(x) / scale)
    return np.asarray(point.dc)[..., None] / scale + np.asarray(point.ds)[..., None] * base
