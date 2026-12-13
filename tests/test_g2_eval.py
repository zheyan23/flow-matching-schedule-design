"""Checks for paired G2 estimators and resumable evaluation outputs."""

import copy
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import ndtr
import yaml

from experiments import g2_eval
from flow_schedule.gmm import GMM
from flow_schedule.protocol import write_json


def test_statistical_estimators_match_paired_resamples():
    squared = np.array([1.0, 4.0, 0.5, 4.5])
    original = np.array([0.5, 6.0, 4.0, 6.5])
    indices = np.array([[0, 0, 1, 3], [0, 1, 2, 3], [3, 2, 3, 2]])
    counts = np.array([np.bincount(row, minlength=4) for row in indices])
    bootstrap_rmse = np.sqrt(squared[indices].mean(axis=1))
    bootstrap_original = np.sqrt(original[indices].mean(axis=1))

    metrics = g2_eval.paired_statistics(squared, original, counts)
    assert_allclose([metrics["rmse_ci_low"], metrics["rmse_ci_high"]],
                    np.quantile(bootstrap_rmse, [0.025, 0.975]))
    assert_allclose([metrics["rmse_improvement_ci_low"], metrics["rmse_improvement_ci_high"]],
                    np.quantile(bootstrap_original - bootstrap_rmse, [0.025, 0.975]))
    assert_allclose([metrics["improvement_percent_ci_low"], metrics["improvement_percent_ci_high"]],
                    np.quantile(100 * (1 - bootstrap_rmse / bootstrap_original), [0.025, 0.975]))


def test_sliced_w2_translation_and_right_probability_reference():
    target = np.array([[-2., 0.], [1., 3.], [-1., 1.], [2., 0.]])
    shift = np.array([1.4, 0.9])
    shifted = target + shift
    model = GMM(0.3, 3)
    result = g2_eval.distribution_metrics(shifted, g2_eval.sorted_projections(target), model)
    assert_allclose(result["sliced_w2"], np.linalg.norm(shift) / np.sqrt(2))
    assert_allclose(result["population_right_probability"], 0.3 * ndtr(3) + 0.7 * ndtr(-3))
    assert_allclose(result["right_probability_error"], 0.75 - result["population_right_probability"])


def test_g2_eval_resumes_without_sampling_again(tmp_path, monkeypatch):
    config_path = Path(__file__).resolve().parents[1] / "configs" / "gmm_main.yaml"
    config = copy.deepcopy(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    config["formal"].update(n_steps=[16], test_samples=24, target_samples=24)
    config["ranking"]["bootstrap_resamples"] = 9
    directory = tmp_path / "repeat_0"
    directory.mkdir()

    records = {
        g2_eval._selected_key(method, 16): {"theta": [0.0] * 4, "n_steps": 16 if method == "DIRECT_N" else None}
        for method in g2_eval.METHODS
    }
    write_json(directory / "selected_schedules.json", {"repeat": 0, "schedules": records})

    first = g2_eval.run_g2_eval(config, tmp_path, 0)
    assert len(first) == len(g2_eval.METHODS)
    assert all(row["actual_nfe"] == 16 and row["status"] == "ok" for row in first)
    assert all(row["improvement_percent"] == 0 for row in first)

    def no_sampling(*args):
        raise AssertionError("Resume re-evaluated a completed Euler cell")

    monkeypatch.setattr(g2_eval, "euler", no_sampling)
    resumed = g2_eval.run_g2_eval(config, tmp_path, 0)
    assert resumed == first
