import numpy as np
from numpy.testing import assert_allclose
from scipy.special import ndtri

from experiments.robustness_reference import decimal_inverse_longitudinal
from flow_schedule.gmm import GMM


def test_decimal_inverse_preserves_exact_symmetry():
    model = GMM(p=.5, rho=3.)
    assert_allclose(decimal_inverse_longitudinal(model, .9, 0.), 0., atol=1e-18)
    for s in (.2, .75, 1.):
        right = decimal_inverse_longitudinal(model, s, .84)
        left = decimal_inverse_longitudinal(model, s, -.84)
        assert_allclose(left, -right, atol=1e-17)


def test_hard_quantile_coordinates_agree_with_independent_decimal_inverse():
    model = GMM(rho=6.)
    points = ndtri(.7) + np.array([-5e-14, 0., 5e-14])
    z = np.column_stack((points, np.zeros_like(points)))
    expected = np.array([decimal_inverse_longitudinal(model, 1., point) for point in points])
    actual = model.quantile(1., z, rtol=1e-14, xtol=1e-14)[:, 0]
    assert np.all(np.diff(expected) > 0.)
    assert_allclose(actual, expected, rtol=0., atol=5e-13)
