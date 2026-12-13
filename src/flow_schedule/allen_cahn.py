"""Frozen Allen–Cahn transport and endpoint-preserving schedule integration."""

from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from math import sqrt

import numpy as np
import torch
from torch import nn


GRID_SIZE = 32


class AllenCahnVelocity(nn.Module):
    def __init__(self, unet):
        super().__init__()
        self._arch = unet

    def forward(self, time, x):
        return self._arch(x.unsqueeze(1), time.expand(x.shape[0])).squeeze(1)


def load_velocity(unet_path, checkpoint_path, *, device, dtype):
    """Load and freeze the upstream U-Net for the white-noise checkpoint."""
    spec = spec_from_file_location("allen_cahn_unet", unet_path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    with torch.random.fork_rng(devices=[]):
        unet = module.Unet1D(
            32, dim_mults=(1, 2, 2, 2), channels=1, out_dim=1,
            learned_sinusoidal_cond=True, random_fourier_features=False,
        )
    field = AllenCahnVelocity(unet)
    weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    field.load_state_dict(weights, strict=True)
    return field.to(device=device, dtype=dtype).eval().requires_grad_(False)


def white_noise(n, *, generator, device, dtype):
    """Match the real part of the upstream unnormalized inverse FFT in law."""
    return sqrt(GRID_SIZE) * torch.randn(
        (n, GRID_SIZE), generator=generator, device=device, dtype=dtype,
    )


@dataclass(frozen=True)
class IntegrationResult:
    endpoint: torch.Tensor
    nonfinite: torch.Tensor
    nfe: int
    jvp_calls: int = 0
    w: torch.Tensor | None = None


def _schedule_points(schedule, times, x):
    point = schedule.evaluate(times)
    values = np.stack((point.s, point.c, point.ds, point.dc, point.dds, point.ddc), axis=-1)
    return torch.as_tensor(values, device=x.device, dtype=x.dtype)


def _velocity(field, point, x):
    s, c, ds, dc, _, _ = point.unbind()
    return (dc / c) * x + (c * ds) * field(s, x / c)


def _directional_derivative(field, point, x, direction, v):
    s, c, ds, dc, dds, ddc = point.unbind()
    y = x / c
    rate = dc / c
    y_direction = (direction - dc * y) / c
    _, dv = torch.func.jvp(field, (s, y), (ds, y_direction))
    return ((ddc / c - rate.square()) * x + rate * direction
            + (dc * ds + c * dds) * v + (c * ds) * dv)


def _augmented_rhs(field, point, state):
    x, w = state.chunk(2, dim=-1)
    s, c, ds, dc, _, _ = point.unbind()
    v = field(s, x / c)
    dx = (dc / c) * x + (c * ds) * v
    dw = _directional_derivative(field, point, x, dx + w, v)
    return torch.cat((dx, dw), dim=-1)


@torch.no_grad()
def transformed_velocity(field, schedule, t, x):
    return _velocity(field, _schedule_points(schedule, t, x), x)


@torch.no_grad()
def transformed_directional_derivative(field, schedule, t, x, direction):
    """Differentiate the transformed field in the joint direction (1, direction)."""
    point = _schedule_points(schedule, t, x)
    s, c, *_ = point.unbind()
    return _directional_derivative(field, point, x, direction, field(s, x / c))


@torch.no_grad()
def euler(field, schedule, z, n_steps):
    """Use exactly N Euler steps and network calls on [0, 1]."""
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    x = z
    points = _schedule_points(schedule, np.arange(n_steps) / n_steps, x)
    nonfinite = ~x.isfinite().all(dim=-1)
    for point in points:
        x = x + _velocity(field, point, x) / n_steps
        nonfinite |= ~x.isfinite().all(dim=-1)
    return IntegrationResult(x, nonfinite, n_steps)


@torch.no_grad()
def rk4(field, schedule, z, n_steps, *, leading=False):
    """Integrate X and optionally w' = Df(t, X)[1, f(t, X) + w]."""
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    points = _schedule_points(schedule, np.arange(2 * n_steps + 1) / (2 * n_steps), z)
    state = torch.cat((z, torch.zeros_like(z)), dim=-1) if leading else z
    h = 1.0 / n_steps

    def rhs(point, state):
        if not leading:
            return _velocity(field, point, state)
        return _augmented_rhs(field, point, state)

    nonfinite = ~state.isfinite().all(dim=-1)
    for i in range(0, 2 * n_steps, 2):
        k1 = rhs(points[i], state)
        k2 = rhs(points[i + 1], state + (h / 2) * k1)
        k3 = rhs(points[i + 1], state + (h / 2) * k2)
        k4 = rhs(points[i + 2], state + h * k3)
        state = state + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        nonfinite |= ~torch.stack((k1, k2, k3, k4, state)).isfinite().all(dim=(0, 2))
    if leading:
        x, w = state.chunk(2, dim=-1)
        return IntegrationResult(x, nonfinite, 8 * n_steps, 4 * n_steps, w)
    return IntegrationResult(state, nonfinite, 4 * n_steps)


@torch.no_grad()
def leading_dop853(field, schedule, z, rtol, *, max_step=0.05):
    """Integrate the augmented ODE with a float64 DOP853 state and a Torch RHS in z.dtype."""
    from scipy.integrate import solve_ivp

    initial = torch.cat((z, torch.zeros_like(z)), dim=-1)
    failed = ~initial.isfinite().all(dim=-1)
    initial = torch.where(failed[:, None], 0.0, initial)

    def rhs(t, state):
        stage = torch.as_tensor(state.reshape(initial.shape), device=z.device, dtype=z.dtype)
        derivative = _augmented_rhs(field, _schedule_points(schedule, t, z), stage)
        failed.logical_or_(~derivative.isfinite().all(dim=-1))
        return torch.where(failed[:, None], 0.0, derivative).cpu().numpy().ravel()

    solution = solve_ivp(rhs, (0.0, 1.0), initial.cpu().numpy().ravel(), method="DOP853",
                         rtol=rtol, atol=rtol / 10, max_step=max_step)
    if not solution.success:
        failed.fill_(True)
    x, w = torch.as_tensor(solution.y[:, -1].reshape(initial.shape), device=z.device).chunk(
        2, dim=-1)
    failed |= ~(x.isfinite().all(dim=-1) & w.isfinite().all(dim=-1))
    return IntegrationResult(x, failed, 2 * solution.nfev, solution.nfev, w)
