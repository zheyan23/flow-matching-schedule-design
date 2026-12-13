"""Check residual bookkeeping and order-window handling at the numerical floor."""

import numpy as np

from experiments.second_g1 import SERIES, _metrics, _order_windows, _rate


def test_second_residuals_and_mse_use_the_full_signed_vector():
    n = 16
    w = np.array([[1.0, 2.0], [3.0, 4.0]])
    q = np.array([[-3.0, 2.0], [0.0, -1.0]])
    cubic = np.array([[0.5, 0.0], [0.0, -1.0]]) / n**3
    error = -w / (2 * n) + q / n**2 + cubic
    row, leading_residual, second_residual = _metrics(error, w, q, n, 1e-4, 1e-6, 1e-6, 0.05)
    np.testing.assert_array_equal(leading_residual, q / n**2 + cubic)
    np.testing.assert_array_equal(second_residual, cubic)
    np.testing.assert_allclose(
        row["squared_vector_prediction_mse"] - row["strict_third_order_mse"],
        row["partial_fourth_order_q_squared_mse"],
    )
    assert row["endpoint_resolved"] and row["leading_residual_resolved"]
    assert not row["second_residual_resolved"]


def test_unresolved_interval_interrupts_near_order_window():
    budgets = [32, 64, 128, 256, 512, 1024]
    rows = [{"N": n} for n in budgets]
    for name, order in SERIES.items():
        for i, row in enumerate(rows):
            row[f"{name}_order_from_previous"] = _rate(
                budgets[i - 1]**(-order), row["N"]**(-order), row["N"] / budgets[i - 1],
            ) if i else None
            row[f"{name}_interval_resolved"] = bool(i) and not (name == "second_residual" and i == 2)
    windows = _order_windows(rows, tolerance=0.2, consecutive=3)
    assert windows["endpoint"]["first_supported_left_N"] == 32
    assert windows["leading_residual"]["first_supported_left_N"] == 32
    assert windows["second_residual"]["first_supported_left_N"] == 128
