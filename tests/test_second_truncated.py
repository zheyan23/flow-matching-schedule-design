import numpy as np

from experiments.second_truncated import _case_audit, mse_components
from flow_schedule.second import second_per_sample


def test_truncated_keeps_negative_score_and_omits_square_term():
    w = np.array([[2., 3.], [1., -2.]])
    q = np.array([[8., 12.], [-4., 8.]])
    lead, cross, square, truncated = mse_components(w, q, 4)
    np.testing.assert_array_equal(lead, [13/64, 5/64])
    np.testing.assert_array_equal(cross, [-52/64, 20/64])
    np.testing.assert_array_equal(truncated, [-39/64, 25/64])
    np.testing.assert_array_equal(truncated + square, second_per_sample(w, q, 4))
    next_parts = mse_components(w, q, 8)
    for idx, scale in enumerate([4, 8, 16]):
        np.testing.assert_array_equal(next_parts[idx], (lead, cross, square)[idx] / scale)


def test_pair_audit_identifies_which_component_swaps_order():
    diag = {"LEAD": np.array([64., 16.]), "matched_lead": np.array([[1., .25]]),
            "cross": np.array([[-2., 0.]]), "partial_fourth": np.array([[2., 0.]]),
            "SECOND_TRUNCATED": np.array([[-1., .25]]), "SECOND": np.array([[1., .25]]),
            "DIRECT_N": np.array([[1., 2.]])}
    row = {"transition": "introduced", "eligible_in_both_filtered_rates": "True",
           "left_candidate": "a", "right_candidate": "b"}
    ranking = {key: {"score_tie_atol": 1e-12, "error_tie_atol": 1e-12}
               for key in ("LEAD", "SECOND_TRUNCATED", "SECOND")}
    (audit,) = _case_audit(diag, 4, 0, [row], {"a": 0, "b": 1}, ranking)
    assert audit["cross_changes_order"] and audit["partial_fourth_changes_order"]
    assert audit["truncated_agrees_with_actual"] and not audit["truncated_numerical_tie"]
