import numpy as np
import pytest

from flow_schedule.gmm import GMM, transformed_velocity
from flow_schedule.objectives import (
    bound,
    bound_from_samples,
    euler,
    global_jacobian_norm,
    leading,
    lip,
    transformed_acceleration,
)
from flow_schedule.schedule import Schedule


class LinearField:
    def __init__(self, rate):
        self.rate = rate
        self.times = []

    def velocity(self, t, x):
        self.times.append(t)
        return self.rate * x

    def velocity_jacobian_acceleration(self, t, x):
        v = self.velocity(t, x)
        return v, np.full_like(x, self.rate), self.rate * v


class TimeOnlyField:
    def velocity(self, t, x):
        return np.full_like(x, t**2)

    def velocity_jacobian_acceleration(self, t, x):
        return self.velocity(t, x), np.zeros_like(x), np.full_like(x, 2 * t)


@pytest.mark.parametrize("rate", [-1.0, 1.0])
def test_linear_field_euler_count_and_leading_identity(rate):
    z = np.array([[1.25, -0.5], [0.5, 2.0], [-1.25, 0.5]])
    identity = Schedule(np.zeros(4))
    model = LinearField(rate)
    for n in (4, 16, 64):
        model.times.clear()
        result = euler(model, identity, z, n)
        assert result.nfe == len(model.times) == n
        np.testing.assert_array_equal(model.times, np.arange(n) / n)
        np.testing.assert_allclose(result.endpoint, (1 + rate / n)**n * z, rtol=1e-14)
        assert not result.nonfinite.any()
        assert (result.max_norm + 1e-14 >= np.linalg.norm(result.endpoint, axis=1)).all()
    model.times.clear()
    result = leading(model, identity, z, steps=128)
    assert result.nfe == len(model.times) == 512
    np.testing.assert_allclose(result.endpoint, np.exp(rate) * z, rtol=1e-9)
    np.testing.assert_allclose(result.w, rate**2 * np.exp(rate) * z, rtol=1e-9)
    np.testing.assert_allclose(result.per_sample, np.sum(result.w**2, axis=1))


def test_time_only_field_keeps_leading_error_sign_and_factor():
    z = np.array([[0.5, -1.0], [1.0, 0.0]])
    identity = Schedule(np.zeros(4))
    model = TimeOnlyField()
    exact = z + 1 / 3
    result = leading(model, identity, z, steps=8)
    np.testing.assert_allclose(result.endpoint, exact, atol=1e-14)
    np.testing.assert_allclose(result.w, np.ones_like(z), atol=1e-14)
    for n in (4, 16, 64):
        error = euler(model, identity, z, n).endpoint - exact
        np.testing.assert_allclose(error, -1 / (2 * n) + 1 / (6 * n**2), atol=1e-14)


def test_euler_tracks_failures_without_removing_samples():
    class FailingField:
        def velocity(self, t, x):
            out = np.ones_like(x)
            if t >= 0.25:
                out[1, 0] = np.inf
            return out

    z = np.array([[1.0, 2.0], [-1.0, 3.0]])
    result = euler(FailingField(), Schedule(np.zeros(4)), z, 4)
    assert result.nfe == 4
    np.testing.assert_array_equal(result.nonfinite, [False, True])
    np.testing.assert_allclose(result.endpoint[0], z[0] + 1)
    assert result.endpoint.shape == z.shape


def test_transformed_acceleration_matches_material_difference():
    model = GMM()
    schedule = Schedule([0.45, -0.2, -0.25, 0.8])
    x = np.array([[0.4, -2.3], [-1.6, 0.7], [2.1, -0.4]])
    epsilon = 1e-4
    for t in (0.15, 0.35, 0.6, 0.83):
        point = schedule.evaluate(t)
        velocity = transformed_velocity(model, point, x)

        def offset_velocity(offset):
            return transformed_velocity(model, schedule.evaluate(t + offset), x + offset * velocity)

        expected = (
            8 * (offset_velocity(epsilon) - offset_velocity(-epsilon))
            - (offset_velocity(2 * epsilon) - offset_velocity(-2 * epsilon))
        ) / (12 * epsilon)
        np.testing.assert_allclose(transformed_acceleration(model, point, x), expected, rtol=2e-8, atol=1e-8)


def test_exact_global_amplification_at_both_extremes():
    model = GMM()
    schedule = Schedule([0.45, -0.2, -0.25, 0.8])
    point = schedule.evaluate(np.array([0.08, 0.31, 0.69, 0.92]))
    gamma = 0.5 * np.log(model.p / (1 - model.p))
    q = (1 - point.s)**2 + point.s**2
    y = np.zeros((len(point.s), 3, 2))
    y[:, 0, 0] = -gamma * q / (point.s * model.rho)
    y[:, 1, 0] = -1e4
    y[:, 2, 0] = 1e4
    a = (point.dc / point.c)[:, None, None] + point.ds[:, None, None] * model.jacobian_diagonal(
        point.s[:, None], y
    )
    exact = global_jacobian_norm(model, point)
    np.testing.assert_allclose(exact, np.max(np.abs(a), axis=(1, 2)), rtol=1e-13)
    rng = np.random.default_rng(421)
    random_states = rng.normal(size=(len(point.s), 32, 2))
    random_a = (point.dc / point.c)[:, None, None] + point.ds[:, None, None] * model.jacobian_diagonal(
        point.s[:, None], random_states
    )
    assert (np.max(np.abs(random_a), axis=(1, 2)) <= exact + 1e-12).all()


def test_bound_averages_squares_before_taking_rms():
    time = np.array([0.0, 0.25, 1.0])
    acceleration_squared = np.array([[1.0, 9.0], [0.0, 8.0], [9.0, 9.0]])
    expected = np.sqrt(5.0) / 8 + 1.0 + 3.0 * 3 / 8
    actual = bound_from_samples(acceleration_squared, time, np.zeros(3))
    assert actual == pytest.approx(expected)


@pytest.mark.parametrize("theta", [[0.0] * 4, [1.0, -1.0, -1.0, 1.0]])
def test_objective_resolution_and_population_bound_smoke(theta):
    model = GMM()
    schedule = Schedule(theta)
    z = np.random.default_rng(9).normal(size=(128, 2))
    marginal_rng = np.random.default_rng(12)
    eta = marginal_rng.normal(size=(128, 2))
    component = np.where(marginal_rng.random(128) < model.p, 1, -1)
    lead = leading(model, schedule, z, steps=512)
    lead_fine = leading(model, schedule, z, steps=1024)
    lip_coarse = lip(model, schedule, eta, component, nodes=128)
    lip_fine = lip(model, schedule, eta, component, nodes=256)
    bound_coarse = bound(model, schedule, eta, component, steps=512)
    bound_fine = bound(model, schedule, eta, component, steps=1024)
    if not np.isclose(bound_coarse.value, bound_fine.value, rtol=1e-4, atol=1e-9):
        bound_coarse, bound_fine = bound_fine, bound(model, schedule, eta, component, steps=2048)
    for coarse, fine in (
        (lead.value, lead_fine.value), (lip_coarse.value, lip_fine.value),
        (bound_coarse.value, bound_fine.value),
    ):
        np.testing.assert_allclose(coarse, fine, rtol=1e-4, atol=1e-9)
    assert np.sqrt(lead_fine.value) <= bound_fine.value
    assert lip_fine.value == lip_fine.per_sample.mean()
    assert bound_fine.value == bound_from_samples(
        bound_fine.acceleration_squared, bound_fine.time, bound_fine.amplification
    )

