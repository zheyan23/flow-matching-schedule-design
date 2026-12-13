from itertools import product

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import solve_ivp
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri

from flow_schedule.gmm import (
    GMM,
    transformed_jacobian_diagonal,
    transformed_velocity,
    variance,
)
from flow_schedule.schedule import Schedule


def test_schedule_endpoints_monotonicity_and_quadrature():
    rng = np.random.default_rng(np.random.SeedSequence([20261201, 1, 1, 0, 73]))
    corners = list(product((-1.0, 1.0), repeat=4))
    parameters = [(0.0,) * 4, *corners, *rng.uniform(-1.0, 1.0, (20, 4))]
    time = np.linspace(0.0, 1.0, 257)
    for theta in parameters:
        point = Schedule(theta).evaluate(time)
        fine = Schedule(theta, order=128).evaluate(time)
        assert_array_equal(point.s[[0, -1]], [0.0, 1.0])
        assert_array_equal(point.c[[0, -1]], [1.0, 1.0])
        assert_array_equal(point.alpha[[0, -1]], [1.0, 0.0])
        assert_array_equal(point.beta[[0, -1]], [0.0, 1.0])
        assert np.all(np.diff(point.s) > 0)
        assert np.all(point.c >= np.exp(-4.0))
        assert np.all(point.ds >= np.exp(-4.0) / 2.0)
        assert np.all(point.dalpha < 0)
        assert np.all(point.dbeta > 0)
        for field in ("s", "c", "ds", "dc", "dds", "ddc", "ddds", "dddc"):
            assert_allclose(getattr(point, field), getattr(fine, field), atol=1e-10, rtol=0.0)
    identity = Schedule((0.0,) * 4).evaluate(time)
    assert_array_equal(identity.s, time)
    assert_array_equal(identity.ds, np.ones_like(time))
    time_only = Schedule((0.75, -0.5, 0.75, -0.5)).evaluate(time)
    assert_array_equal(time_only.c, np.ones_like(time))
    assert_array_equal(time_only.dc, np.zeros_like(time))


def test_schedule_analytic_derivatives_agree_with_finite_differences():
    schedule = Schedule((0.9, -0.45, -0.65, 0.25))
    time = np.linspace(0.03, 0.97, 23)
    h = 2e-5
    points = [schedule.evaluate(time + offset * h) for offset in (-2, -1, 0, 1, 2)]
    for value, derivative in (
        ("s", "ds"), ("ds", "dds"), ("dds", "ddds"),
        ("c", "dc"), ("dc", "ddc"), ("ddc", "dddc"),
        ("alpha", "dalpha"), ("beta", "dbeta"),
    ):
        a, b, _, d, e = [getattr(point, value) for point in points]
        finite = (a - 8.0 * b + 8.0 * d - e) / (12.0 * h)
        assert_allclose(getattr(points[2], derivative), finite, atol=2e-9, rtol=2e-9)


def test_gmm_velocity_matches_conditional_gaussian_velocity():
    model = GMM()
    time = np.array([0.0, 0.17, 0.5, 0.93, 1.0])
    state = np.array([[-0.6, 0.4], [0.85, -1.7], [-1.2, 0.1]])
    means = np.array([[model.rho, 0.0], [-model.rho, 0.0]])
    q = variance(time)[:, None, None]
    centered = state[None, :, None, :] - time[:, None, None, None] * means
    log_prob = np.log([model.p, 1 - model.p]) - np.sum(centered**2, axis=-1) / (2.0 * q)
    posterior = np.exp(log_prob - logsumexp(log_prob, axis=-1, keepdims=True))
    conditional = (2.0 * time - 1.0)[:, None, None, None] * centered / q[..., None] + means
    expected = np.sum(posterior[..., None] * conditional, axis=-2)
    assert_allclose(model.velocity(time[:, None], state), expected, atol=2e-14, rtol=2e-14)
    assert_allclose(model.velocity(0, state), -state + (2 * model.p - 1) * means[0])
    assert_array_equal(model.velocity(1.0, state), state)


def test_gmm_spatial_and_time_derivatives():
    model = GMM()
    t = np.array([0.19, 0.41, 0.67, 0.89])[:, None]
    x = np.array([[-1.7, 0.9], [-0.15, -1.1], [0.2, 0.7], [1.2, -0.3]])
    d1, d2 = np.array([0.8, -1.4]), np.array([-0.55, 0.4])
    h = 1e-5
    v, a_diag, acceleration = model.velocity_jacobian_acceleration(t, x)
    assert_allclose(v, model.velocity(t, x), rtol=0, atol=0)
    assert_allclose(a_diag, model.jacobian_diagonal(t, x), rtol=0, atol=0)
    v_plus, v_minus = model.velocity(t, x + h * d1), model.velocity(t, x - h * d1)
    assert_allclose(a_diag * d1, (v_plus - v_minus) / (2.0 * h), atol=8e-9, rtol=8e-9)
    a_plus = model.jacobian_diagonal(t, x + h * d2) * d1
    a_minus = model.jacobian_diagonal(t, x - h * d2) * d1
    assert_allclose(model.hessian_action(t, x, d1, d2), (a_plus - a_minus) / (2.0 * h),
                    atol=8e-9, rtol=8e-9)
    time_finite = (model.velocity(t + h, x) - model.velocity(t - h, x)) / (2.0 * h)
    assert_allclose(model.time_derivative(t, x), time_finite, atol=8e-9, rtol=8e-9)
    acc_finite = (model.velocity(t + h, x + h * v) - model.velocity(t - h, x - h * v)) / (2.0 * h)
    assert_allclose(acceleration, acc_finite, atol=3e-8, rtol=3e-8)


def test_transformed_exact_trajectory_and_acceleration():
    model = GMM()
    schedule = Schedule((0.9, -0.45, -0.65, 0.25))
    grid = np.linspace(0.0, 1.0, 11)
    z = np.array([[-2.1, 1.7], [-0.01, -1.0], [0.52, 0.3], [3.8, -0.7]])

    def drift(t, flat):
        return transformed_velocity(model, schedule.evaluate(t), flat.reshape(z.shape)).ravel()

    transformed = solve_ivp(drift, (0, 1), z.ravel(), method="DOP853",
                            t_eval=grid, atol=1e-13, rtol=1e-12)
    assert transformed.success
    point = schedule.evaluate(grid)
    expected = np.stack([c * model.quantile(s, z) for c, s in zip(point.c, point.s)])
    assert_allclose(transformed.y.T.reshape(expected.shape), expected, rtol=1e-9, atol=1e-9)
    assert_allclose(expected[-1], model.quantile(1, z), rtol=0, atol=0)

    t = 0.43
    point = schedule.evaluate(t)
    y = model.quantile(point.s, z)
    x = point.c * y
    v, jac, a = model.velocity_jacobian_acceleration(point.s, y)
    rhs = point.ddc * y + (2 * point.dc * point.ds + point.c * point.dds) * v + point.c * point.ds**2 * a
    assert_allclose(transformed_jacobian_diagonal(model, point, x), point.dc / point.c + point.ds * jac)
    h = 1e-5
    dx = transformed_velocity(model, point, x)
    plus = transformed_velocity(model, schedule.evaluate(t + h), x + h * dx)
    minus = transformed_velocity(model, schedule.evaluate(t - h), x - h * dx)
    assert_allclose(rhs, (plus - minus) / (2 * h), rtol=5e-8, atol=5e-8)


def test_main_quantiles_agree_with_ode_and_stable_tail_probabilities():
    model = GMM()
    valley_z = ndtri(1 - model.p)
    z1 = np.array([-40, -12, -3, -1, 0, valley_z - 1e-7, valley_z, valley_z + 1e-7, 1, 3, 12, 40])
    z = np.stack((z1, z1 / 10.0), axis=-1)
    grid = (0.0, 0.12, 0.47, 0.76, 1.0)
    ode = model.ode_reference(z, grid)
    quantiles = np.stack([model.quantile(s, z) for s in grid])
    assert_allclose(quantiles, ode, atol=1e-9, rtol=1e-10)
    for s, y in zip(grid, quantiles):
        y1 = y[:, 0]
        sigma = np.sqrt(variance(s))
        upper = np.where(z1 > 0, -1.0, 1.0)
        cdf = model.p * ndtr((y1 - s * model.rho) / sigma)
        cdf += (1.0 - model.p) * ndtr((y1 + s * model.rho) / sigma)
        assert_allclose(cdf, ndtr(z1), atol=1e-12, rtol=0)
        log_tail = np.logaddexp(
            np.log(model.p) + log_ndtr(upper * (y1 - s * model.rho) / sigma),
            np.log1p(-model.p) + log_ndtr(upper * (y1 + s * model.rho) / sigma),
        )
        assert_allclose(log_tail, log_ndtr(-np.abs(z1)), atol=5e-11, rtol=1e-12)


def test_hard_quantile_resolves_variations_near_cdf_valley():
    model = GMM(rho=6.0)
    center = ndtri(1.0 - model.p)
    epsilon = 5e-14
    source = np.array([center - epsilon, center, center + epsilon])
    reference = model.quantile(1.0, np.stack((source, np.zeros_like(source)), axis=-1),
                              xtol=5e-15, rtol=5e-15)[:, 0]
    assert np.all(np.diff(reference) > 0)
    density = lambda v: np.exp(-v**2 / 2) / np.sqrt(2 * np.pi)
    target_density = model.p * density(reference[1] - model.rho)
    target_density += (1.0 - model.p) * density(reference[1] + model.rho)
    implied_derivative = density(center) / target_density
    assert_allclose((reference[2] - reference[0]) / (source[2] - source[0]), implied_derivative,
                    rtol=1e-7, atol=0.0)
