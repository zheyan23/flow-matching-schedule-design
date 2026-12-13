"""Checks for frozen-score selection and the SECOND transition denominators."""

import numpy as np
import pytest

from experiments.second_rank import _prepare_augmentations, _selected_indices, pair_transitions
from flow_schedule.gmm import GMM


def test_finite_validation_minima_use_frozen_order_for_ties():
    scores = np.array([[2., 1., 1.], [np.nan, np.inf, 4.]])
    np.testing.assert_array_equal(_selected_indices(scores), [1, 2])
    with pytest.raises(ValueError, match="no finite candidates"):
        _selected_indices([[np.nan, np.inf]])


def test_transitions_count_only_pairs_comparable_for_both_scores():
    lead = {
        "failed": np.array([False, False, False, False, True, False]),
        "tied": np.array([False, False, False, False, False, False]),
        "resolved": np.array([True, True, True, False, False, True]),
        "inversion": np.array([True, False, True, False, False, True]),
    }
    second = {
        "failed": np.zeros(6, dtype=bool),
        "tied": np.array([False, False, False, False, False, True]),
        "resolved": np.array([True, False, True, True, True, False]),
        "inversion": np.array([False, True, True, False, True, False]),
    }
    result, states, resolved = pair_transitions(lead, second)
    assert result["comparable_raw_pairs"] == 4
    assert result["comparable_resolved_pairs"] == 2
    assert result["excluded_from_shared_raw_pairs"] == 2
    assert result["raw_repaired"] == result["raw_introduced"] == 1
    assert result["resolved_repaired"] == 1 and result["resolved_introduced"] == 0
    assert result["raw_persistent_reversal"] == result["raw_concordant_both"] == 1
    np.testing.assert_array_equal(np.flatnonzero(states["introduced"]), [1])
    np.testing.assert_array_equal(np.flatnonzero(resolved), [0, 2])


def test_windows_spawn_checkpoints_match_serial_and_resume(tmp_path):
    model = GMM(p=.3, rho=3.)
    candidates = [{"id": "a", "theta": [0., 0., 0., 0.]},
                  {"id": "b", "theta": [.2, -.3, .4, -.5]}]
    z = np.array([[.17, .41], [-.14, .53]])
    paths = [tmp_path / "serial", tmp_path / "parallel"]
    hashes = {"policy": "test", "validation": "test"}
    for raw, workers in zip(paths, (1, 2)):
        raw.mkdir()
        previous, _ = _prepare_augmentations(model, z, raw, candidates, hashes, "validation", 8, 16, 12, workers)
        assert not previous
        old, _ = _prepare_augmentations(model, z, raw, candidates, hashes, "validation", 8, 16, 12, workers)
        assert old == {"a", "b"}
    for name in ("a", "b"):
        with np.load(paths[0] / f"{name}.npz") as serial, np.load(paths[1] / f"{name}.npz") as parallel:
            for key in ("endpoint", "w", "q", "endpoint_refined", "w_refined", "q_refined"):
                np.testing.assert_array_equal(serial[key], parallel[key])


def test_validation_split_constructs_model_and_returns_all_budgets(tmp_path):
    from experiments.second_rank import BUDGETS, _measure_split

    formal = tmp_path / "formal"
    root = formal / "raw" / "g3" / "validation"
    root.mkdir(parents=True)
    candidate = {"id": "candidate_000", "theta": [0.0, 0.0, 0.0, 0.0]}
    z = np.array([[0.1, -0.5], [0.2, 1.2]])
    np.savez(root / "candidate_000.npz", bank_sha256="bank", theta=candidate["theta"],
             nfe=BUDGETS, j_per_sample=np.ones(len(z)), fn_per_sample=np.ones((len(BUDGETS), len(z))),
             lead_seconds=0.1, augmented_evaluations=8)
    config = {
        "case": {"p": 0.3, "rho": 3.0}, "formal": {"n_steps": list(BUDGETS)},
        "numerics": {"objective_rtol": 1e-4, "objective_atol_scale": 1e-10},
    }
    values, precision, _, costs, _ = _measure_split(
        config, formal, tmp_path / "extension", "validation", [candidate],
        {"bank": "bank", "validation": "validation", "policy": "policy"},
        z, z, np.eye(len(z)), 2, 4, 64, 1,
    )
    assert values["second"].shape == (len(BUDGETS), 1)
    assert len(precision) == len(BUDGETS) and costs[0]["q_stage_batched_calls"] == 8

