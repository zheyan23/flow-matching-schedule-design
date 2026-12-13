import numpy as np
import pytest

from flow_schedule.gmm import GMM, transformed_jacobian_diagonal, transformed_velocity
from flow_schedule.objectives import leading, transformed_acceleration
from flow_schedule.schedule import Schedule
from flow_schedule.second import _FlowTerms, _integrate, _transformed_terms, second, second_per_sample


@pytest.mark.parametrize("rate", [-1.0, 0.0, 1.0])
def test_constant_rate_has_log_product_coefficients(rate):
    z = np.array([[-0.6, 1.7], [0.3, -0.1]])

    def terms(_, x):
        zero = np.zeros_like(x)
        return _FlowTerms(rate * x, rate, rate**2 * x, zero, rate**3 * x, zero)

    steps = 128
    result = _integrate(z, steps, terms)
    exact = np.exp(rate) * z
    assert result.nfe == 4 * steps
    np.testing.assert_allclose(result.endpoint, exact, rtol=1e-9)
    np.testing.assert_allclose(result.w, rate**2 * exact, rtol=1e-9)
    np.testing.assert_allclose(result.q, (rate**3 / 3 + rate**4 / 8) * exact, rtol=1e-9)


def test_pure_time_field_matches_euler_sum_exactly():
    z = np.array([[-0.6, 1.7], [0.3, -0.1]])
    steps = 8

    def terms(index, x):
        t = index / (2 * steps)
        field = np.ones_like(x)
        zero = np.zeros_like(x)
        return _FlowTerms(t**2 * field, zero, 2 * t * field, zero, 2 * field, zero)

    result = _integrate(z, steps, terms)
    np.testing.assert_allclose(result.endpoint, z + 1 / 3, atol=1e-14)
    np.testing.assert_allclose(result.w, 1, atol=1e-14)
    np.testing.assert_allclose(result.q, 1 / 6, atol=1e-14)
    for n in [4, 8, 16, 64]:
        error = np.sum((np.arange(n) / n)**2) / n - 1 / 3
        np.testing.assert_allclose(-result.w / (2 * n) + result.q / n**2, error, atol=1e-14)
        np.testing.assert_allclose(second_per_sample(result.w, result.q, n), 2 * error**2, atol=1e-15)


def test_linear_time_varying_rate_includes_material_jacobian_term():
    # For x'=t*x the Euler product has log ratio 1/2 - 2h/3 + h²/3 + O(h³).
    z = np.array([[-0.6, 1.7], [0.3, -0.1]])
    steps = 160

    def terms(index, x):
        t = index / (2 * steps)
        return _FlowTerms(t * x, t, (1 + t**2) * x, 1, (3 * t + t**3) * x, 0)

    result = _integrate(z, steps, terms)
    exact = np.exp(0.5) * z
    np.testing.assert_allclose(result.endpoint, exact, rtol=1e-8)
    np.testing.assert_allclose(result.w, exact * 4 / 3, rtol=1e-8)
    np.testing.assert_allclose(result.q, exact * 5 / 9, rtol=1e-8)


def test_quadratic_field_matches_closed_form_with_nonzero_hessian():
    # Direct integration with factor (1-t*z)^2 gives closed forms for w and q.
    z = np.array([[0.25, 0.39], [-0.25, 0.0]])
    u = 1 - z
    log_u = np.log(u)
    expected_w = -2 * z**2 * log_u / u**2
    expected_q = z**3 * ((log_u**2 - log_u + 0.5) / u - 0.5) / u**2

    def terms(_, x):
        return _FlowTerms(x**2, 2 * x, 2 * x**3, 2 * x**2, 6 * x**4, 2)

    result = _integrate(z, 128, terms)
    np.testing.assert_allclose(result.endpoint, z / u, rtol=2e-9)
    np.testing.assert_allclose(result.w, expected_w, rtol=2e-9)
    np.testing.assert_allclose(result.q, expected_q, rtol=2e-9)


def test_gmm_transformed_terms_match_material_and_spatial_differences():
    model = GMM()
    schedule = Schedule([0.45, -0.2, -0.25, 0.8])
    x = np.array([[0.4, -2.3], [-1.6, 0.7], [2.1, -0.4]])
    step = 1e-4

    def difference(function):
        return (8 * (function(step) - function(-step)) - (function(2 * step) - function(-2 * step))) / (12 * step)

    for t in (0.15, 0.35, 0.6, 0.83):
        point = schedule.evaluate(t)
        terms = _transformed_terms(model, point, x)
        v = transformed_velocity(model, point, x)
        np.testing.assert_allclose(terms.velocity, v, rtol=1e-14)
        np.testing.assert_allclose(terms.jacobian, transformed_jacobian_diagonal(model, point, x), rtol=1e-14)
        np.testing.assert_allclose(terms.acceleration, transformed_acceleration(model, point, x), rtol=1e-14)
        jerk = difference(lambda h: transformed_acceleration(model, schedule.evaluate(t + h), x + h * v))
        rate = difference(lambda h: transformed_jacobian_diagonal(model, schedule.evaluate(t + h), x + h * v))
        hessian = difference(lambda h: transformed_jacobian_diagonal(model, point, x + h))
        np.testing.assert_allclose(terms.jerk, jerk, rtol=1e-7, atol=2e-7)
        np.testing.assert_allclose(terms.jacobian_rate, rate, rtol=1e-7, atol=2e-7)
        np.testing.assert_allclose(terms.hessian_diagonal, hessian, rtol=1e-7, atol=2e-7)


def test_gmm_transverse_coefficients_match_euler_maclaurin_and_leading():
    # The transverse scalar field has a(t)=(2t-1)/Q_t. The log Euler product
    # has h coefficient -(1/2+pi/4) and zero h² coefficient by symmetry.
    z = np.array([[-0.6, 1.7], [0.3, -0.1], [0.52, 2.0]])
    model = GMM()
    schedule = Schedule(np.zeros(4))
    result = second(model, schedule, z, steps=256)
    previous = leading(model, schedule, z, steps=256)
    log_term = -0.5 - np.pi / 4
    np.testing.assert_allclose(result.endpoint, previous.endpoint, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(result.w, previous.w, atol=1e-12, rtol=1e-13)
    np.testing.assert_allclose(result.endpoint[:, 1], z[:, 1], rtol=1e-10)
    np.testing.assert_allclose(result.w[:, 1], -2 * log_term * z[:, 1], rtol=2e-9)
    np.testing.assert_allclose(result.q[:, 1], log_term**2 / 2 * z[:, 1], rtol=2e-9)
