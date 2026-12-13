"""Check G2's reference endpoint coordinates on the frozen noise streams."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import log_ndtr, ndtri
import yaml

from experiments.robustness_reference import (
    _inverse_condition, _references, _rms, decimal_inverse_longitudinal,
)
from experiments.run_gmm import source_hashes
from flow_schedule.gmm import GMM
from flow_schedule.protocol import rng, seed_tuple, sha256_file, write_csv, write_json


def _precision(model, noise, coarse, reference):
    x = reference[:, 0]
    z = noise[:, 0]
    sign = np.where(z > 0, -1., 1.)
    mixture_log_tail = np.logaddexp(
        np.log(model.p)+log_ndtr(sign*(x-model.rho)),
        np.log1p(-model.p)+log_ndtr(sign*(x+model.rho)),
    )
    return {
        "samples": len(noise),
        "coarse_refined_rmse": _rms(coarse-reference),
        "coarse_refined_coordinate_max": float(np.max(np.abs(coarse-reference))),
        "bracket_violations": int(np.count_nonzero((x < z-model.rho) | (x > z+model.rho))),
        "max_log_tail_roundtrip_error": float(np.max(np.abs(mixture_log_tail-log_ndtr(-np.abs(z))))),
        "max_inverse_condition": float(np.max(_inverse_condition(model, 1., z, x))),
    }


def run(config_path, output):
    config = yaml.safe_load(config_path.read_bytes())
    model = GMM(p=config["case"]["p"], rho=config["case"]["rho"])
    num, formal = config["numerics"], config["formal"]
    paths = ("experiments/robustness_reference.py", "experiments/robustness_holdout_reference.py",
             "src/flow_schedule/gmm.py", "src/flow_schedule/protocol.py")
    hashes = source_hashes()
    inputs = {"config_sha256": sha256_file(config_path),
              "source_sha256": {name: hashes[name] for name in paths}}
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "holdout_reference_status.json"
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved["inputs"] != inputs:
            raise ValueError("Existing G2 reference audit corresponds to different inputs.")
        return saved

    started = perf_counter()
    now = datetime.now(timezone.utc)
    test = rng(config, "final_test").standard_normal((formal["test_samples"], 2))
    coarse, reference, ode, tight = [array[0] for array in _references(
        config, model, (1.,), test, config["g1"]["ode_chunk_size"]
    )]
    ultra = model.quantile(1., test, xtol=1e-15, rtol=1e-15)
    center = float(ndtri(1-model.p))
    test_row = {
        "split": "final_test", "repeat": 0, **_precision(model, test, coarse, reference),
        "refined_ultra_quantile_rmse": _rms(reference-ultra),
        "refined_ultra_quantile_coordinate_max": float(np.max(np.abs(reference-ultra))),
        "reference_dop853_rmse": _rms(reference-ode),
        "reference_dop853_coordinate_max": float(np.max(np.abs(reference-ode))),
        "reference_tight_dop853_rmse": _rms(reference-tight),
        "reference_tight_dop853_coordinate_max": float(np.max(np.abs(reference-tight))),
        "closest_valley_source_distance": float(np.min(np.abs(test[:, 0]-center))),
    }
    rows, probes = [test_row], []
    seeds = {"final_test": seed_tuple(config, "final_test")}
    near = np.argsort(np.abs(test[:, 0]-center), kind="stable")[:16]
    for i in near:
        source, exact = test[i, 0], decimal_inverse_longitudinal(model, 1., test[i, 0])
        probes.append({
            "index": int(i), "source_longitudinal": float(source),
            "distance_to_valley_source": float(source-center),
            "decimal_coordinate": exact,
            "coarse_quantile_abs_error": float(abs(coarse[i, 0]-exact)),
            "refined_quantile_abs_error": float(abs(reference[i, 0]-exact)),
            "ultra_quantile_abs_error": float(abs(ultra[i, 0]-exact)),
            "dop853_abs_error": float(abs(ode[i, 0]-exact)),
            "tight_dop853_abs_error": float(abs(tight[i, 0]-exact)),
        })
    for split in ("fit", "validation"):
        for repeat in range(formal["repeats"]):
            seeds[f"{split}_{repeat}"] = seed_tuple(config, split, repeat)
            noise = rng(config, split, repeat).standard_normal((formal[f"{split}_samples"], 2))
            before = model.quantile(1., noise, xtol=num["quantile_xtol"], rtol=num["quantile_rtol"])
            after = model.quantile(1., noise, xtol=num["reference_refined_xtol"], rtol=num["reference_refined_rtol"])
            rows.append({"split": split, "repeat": repeat, **_precision(model, noise, before, after)})
    write_csv(output / "g2_reference_precision.csv", rows)
    write_csv(output / "g2_final_test_nearest_valley.csv", probes)
    np.savez_compressed(output / "g2_reference_arrays.npz", noise=test, reference=reference,
                        coarse=coarse, ultra=ultra, dop853=ode, dop853_tight=tight)
    result = {
        "status": "completed", "case": config["case"], "inputs": inputs,
        "started_utc": now.isoformat(), "seeds": seeds, "final_test": test_row,
        "max_independent_coordinate_delta": {
            key: max(row[key] for row in probes) for key in (
                "coarse_quantile_abs_error", "refined_quantile_abs_error",
                "ultra_quantile_abs_error", "dop853_abs_error", "tight_dop853_abs_error")
        },
        "all_brackets_pass": all(row["bracket_violations"] == 0 for row in rows),
        "elapsed_seconds": perf_counter()-started,
    }
    write_json(checkpoint, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.config, args.output)
    print(f"{result['case']['id']} G2 endpoint checks completed in {result['elapsed_seconds']:.2f}s. "
          f"All analytical brackets passed={result['all_brackets_pass']}.")
    return 0 if result["all_brackets_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
