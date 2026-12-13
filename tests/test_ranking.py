"""Regression checks for frozen candidate and paired G3 statistics."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import yaml

from experiments.g3 import bootstrap_weights, bound_bootstrap, deduplicate, ranking_summary, run_g3
from flow_schedule.gmm import GMM
from flow_schedule.objectives import bound, bound_from_samples
from flow_schedule.protocol import rng
from flow_schedule.schedule import Schedule


def test_weighted_bound_bootstrap_matches_explicit_same_latent_resamples():
    latent_rng = np.random.default_rng(98)
    eta = latent_rng.standard_normal((37, 2))
    component = np.where(latent_rng.random(len(eta)) < 0.3, 1., -1.)
    model = GMM(p=0.3, rho=3.)
    bounded = bound(model, Schedule([0.23, -0.45, -0.71, 0.82]), eta, component, steps=26)
    explicit_indices = np.random.default_rng(123).integers(37, size=(13, 37))
    weights = bootstrap_weights(np.random.default_rng(123), 37, 13)
    explicit = np.asarray([
        bound_from_samples(bounded.acceleration_squared[:, indices], bounded.time, bounded.amplification)
        for indices in explicit_indices
    ])
    for time_chunk in (1, 7, 128):
        weighted = bound_bootstrap(
            bounded.acceleration_squared, bounded.time, bounded.amplification, weights, chunk=time_chunk,
        )
        assert_allclose(weighted, explicit, rtol=8e-15, atol=0.)
    assert_allclose(weights.sum(axis=1), 1)


def test_g3_pair_counts_keep_ties_failures_and_unresolved_separate():
    score = np.array([0., 1., 3.])
    error = np.array([3., 2., 1.])
    score_boot = np.array([[0., 1., 3.], [2., 1., 3.]] * 30)
    error_boot = np.tile(error, (len(score_boot), 1))
    summary, pairs = ranking_summary(score, error, score_boot, error_boot, 1e-12, .95)
    assert summary["raw_reversals"] == summary["included_raw_pairs"] == 3
    assert summary["filtered_reversals"] == summary["included_filtered_pairs"] == 2
    assert summary["statistically_unresolved_pairs"] == 1
    assert summary["spearman"] == -1.
    assert not pairs["resolved"][0]

    score = np.r_[score, 3 + 1e-13, np.nan]
    error = np.r_[error, 1., np.nan]
    summary, _ = ranking_summary(score, error, np.tile(score, (3, 1)), np.tile(error, (3, 1)), 1e-12, .95)
    assert summary["total_pairs"] == 10
    assert summary["failed_pairs"] == 4
    assert summary["numerical_ties"] == 1
    assert summary["included_raw_pairs"] == 5


def test_candidate_bank_dedup_preserves_origins_and_id_order():
    candidates = deduplicate([
        (np.zeros(4), {"kind": "identity"}),
        (np.full(4, 1e-13), {"kind": "fit"}),
        (np.ones(4), {"kind": "sobol"}),
    ], 1e-10)
    assert [row["id"] for row in candidates] == ["candidate_000", "candidate_001"]
    assert candidates[0]["theta"] == [0.] * 4
    assert [x["kind"] for x in candidates[0]["origins"]] == ["identity", "fit"]


def test_small_synthetic_checkpoint_run_remains_resumable(tmp_path):
    config = deepcopy(yaml.safe_load(Path("configs/gmm_main.yaml").read_text(encoding="utf-8")))
    config["formal"].update(repeats=1, n_steps=[8, 32, 128], validation_samples=14)
    config["ranking"].update(diagnostic_samples=15, bootstrap_resamples=6, sobol_power=1, retained_sobol=1)
    config["numerics"].update(aux_steps=16, lip_nodes=16, bound_steps=16)
    repeat = tmp_path / "repeat_0"
    repeat.mkdir()
    model = GMM(p=config["case"]["p"], rho=config["case"]["rho"])
    z = rng(config, "validation").standard_normal((14, 2))
    marginal_rng = rng(config, "marginal_validation")
    np.savez(
        repeat / "fit_validation.npz",
        validation_noise=z, validation_reference=model.quantile(1., z),
        validation_marginal_noise=marginal_rng.standard_normal(z.shape),
        validation_marginal_component=np.where(marginal_rng.random(len(z)) < model.p, 1., -1.),
    )
    names = ["LEAD", "LIP", "BOUND", "LEAD_TIME", "DIRECT_N:8", "DIRECT_N:32", "DIRECT_N:128"]
    fitted = {key: {
        "theta": [0., 0., 0., 0.], "restart": 0, "objective_resolution_passed": True,
    } for key in names}
    (repeat / "selected_schedules.json").write_text(json.dumps({"schedules": fitted}), encoding="utf-8")
    out = run_g3(config, tmp_path)
    assert out["candidate_count"] == 2 and out["n_bootstrap"] == 6
    scores = tmp_path / "ranking.csv"
    expected = scores.read_bytes()
    cached = tmp_path / "raw" / "g3" / "diagnostic" / "candidate_000.npz"
    checkpoint_mtime = cached.stat().st_mtime_ns
    resumed = run_g3(config, tmp_path)
    assert resumed["selection_sha256"] == out["selection_sha256"]
    assert cached.stat().st_mtime_ns == checkpoint_mtime
    assert scores.read_bytes() == expected
