"""Regression checks for the formal fitting protocol and its checkpoints."""

from pathlib import Path

import numpy as np
import yaml

from experiments import g2_fit
from flow_schedule.protocol import rng


def test_g2_small_run_uses_distinct_splits_and_resume(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs" / "gmm_main.yaml").read_text(encoding="utf-8"))
    config["formal"].update(fit_samples=12, validation_samples=14, n_steps=[16], starts=2, maxfev=2)
    config["numerics"].update(aux_steps=16, aux_refined_steps=32, lip_nodes=16,
                              lip_refined_nodes=32, bound_steps=16, bound_refined_steps=32)

    first = g2_fit.run_g2_fit(config, tmp_path, 0)
    output = tmp_path / "repeat_0"
    assert first["optimizer_starts"] == 10
    assert first["elapsed_fit_calls_total"] <= 20
    assert first["schedules"]["DIRECT16_TRANSFER"]["theta"] == first["schedules"]["DIRECT_N:16"]["theta"]
    a = first["schedules"]["LEAD_TIME"]["theta"]
    assert a[:2] == a[2:]
    with np.load(output / "fit_validation.npz") as archive:
        for split, n in (("fit", 12), ("validation", 14)):
            np.testing.assert_array_equal(
                archive[f"{split}_noise"], rng(config, split, 0).standard_normal((n, 2)),
            )
            assert not np.array_equal(archive[f"{split}_marginal_noise"], archive[f"{split}_noise"])
        assert all("test" not in key for key in archive.files)
    assert len(list((output / "optimization").glob("*/*_trace.csv"))) == 10

    # Rebuild the aggregate receipt from complete cell packets without fitting again.
    (output / "selected_schedules.json").unlink()

    def unexpected_optimizer(*args, **kwargs):
        raise AssertionError("completed optimizer restart was run again")

    monkeypatch.setattr(g2_fit, "minimize", unexpected_optimizer)
    resumed = g2_fit.run_g2_fit(config, tmp_path, 0)
    assert resumed["schedules"] == first["schedules"]
    assert resumed["fit_validation_sha256"] == first["fit_validation_sha256"]
    assert resumed["practical_selection_sha256"] == first["practical_selection_sha256"]

