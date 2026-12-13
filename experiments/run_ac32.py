"""Feasibility and fixed-library experiments for the pretrained Allen–Cahn flow."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from importlib import metadata
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
import traceback

import numpy as np
import torch
import yaml

from experiments.run_gmm import ROOT, git_head
from flow_schedule.allen_cahn import (
    euler, leading_dop853, load_velocity, rk4, transformed_directional_derivative,
    transformed_velocity, white_noise,
)
from flow_schedule.protocol import rng, seed_tuple, sha256_file, sobol_candidates, write_csv, write_json
from flow_schedule.schedule import Schedule


def published_file(path, release):
    entry = next(item for item in release["files"] if item["key"] == path.name)
    with path.open("rb") as stream:
        md5 = hashlib.file_digest(stream, "md5").hexdigest()
    if path.stat().st_size != entry["size"] or "md5:" + md5 != entry["checksum"]:
        raise ValueError(f"Incomplete or mismatched Zenodo input: {path}")
    return {"sha256": sha256_file(path), "zenodo_checksum": entry["checksum"],
            "bytes": entry["size"], "url": entry["links"]["self"]}


def noise(config, split, count, device, dtype):
    seed = int(rng(config, split).integers(0, 2**63, dtype=np.uint64))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return white_noise(count, generator=generator, device="cpu", dtype=dtype).to(device)


def rms(values):
    return float(np.sqrt(np.mean(np.asarray(values, dtype=np.float64)**2)))


def per_sample_mse(values):
    return np.square(values, dtype=np.float64).mean(axis=-1)


def evaluate(solver, field, schedule, z, steps, batch_size, **kwargs):
    if z.is_cuda:
        torch.cuda.synchronize(z.device)
        torch.cuda.reset_peak_memory_stats(z.device)
    started = perf_counter()
    pieces = [solver(field, schedule, batch, steps, **kwargs) for batch in z.split(batch_size)]
    if z.is_cuda:
        torch.cuda.synchronize(z.device)
    seconds = perf_counter() - started
    if solver is euler and any(piece.nfe != steps for piece in pieces):
        raise RuntimeError("Euler did not use exactly N forward calls per batch.")
    endpoint = torch.cat([piece.endpoint for piece in pieces]).cpu().numpy()
    failed = torch.cat([piece.nonfinite for piece in pieces]).cpu().numpy()
    w = (torch.cat([piece.w for piece in pieces]).cpu().numpy()
         if pieces[0].w is not None else None)
    cost = {
        "steps": steps if solver is not leading_dop853 else None,
        "rtol": steps if solver is leading_dop853 else None,
        "samples": len(z), "batches": len(pieces), "seconds": seconds,
        "nfe_per_batch": pieces[0].nfe if solver is not leading_dop853 else None,
        "network_calls": sum(piece.nfe for piece in pieces),
        "jvp_calls": sum(piece.jvp_calls for piece in pieces),
        "failed_samples": int(failed.sum()),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(z.device) if z.is_cuda else None,
    }
    return endpoint, w, failed, cost


def projected_seconds(config, profile, forward_batch_seconds):
    batch = config["batch_size"]
    cal, val, test = (math.ceil(config["counts"][split] / batch)
                      for split in ("calibration", "validation", "test"))
    library = config["ranking"]["retained_sobol"] + 1
    shortlist = config["shortlist"] + 1
    # LEAD uses one objective on calibration and coarse/fine validation.
    lead = profile * (library * cal + 3 * shortlist * val)
    direct = forward_batch_seconds * sum(config["budgets"]) * (
        library * cal + shortlist * val + 4 * test
    )
    reference = forward_batch_seconds * 4 * config["reference_steps"] * (cal + val + test)
    return lead + direct + reference


def probe(config, field, device, dtype, output, reference_probe):
    identity = Schedule([0] * 4)
    schedules = [identity, Schedule([1, -1, -1, 1])]
    z = noise(config, "probe", config["probe_samples"], device, dtype)
    n_ref, tolerance = config["reference_steps"], config["auxiliary_rtol"]
    adaptive_options = {"max_step": config["auxiliary_max_step"]}
    costs, arrays, checks = [], {"z": z.cpu().numpy()}, []

    def integrate(solver, schedule, steps, label, **kwargs):
        x, w, failed, cost = evaluate(solver, field, schedule, z, steps, len(z), **kwargs)
        costs.append({"task": label, **cost})
        arrays[label], arrays[label + "_failed"] = x, failed
        if w is not None:
            arrays[label + "_w"] = w
        print(f"{label}: {cost['seconds']:.2f} seconds, {cost['network_calls']} network calls",
              flush=True)
        return x, w

    # Double precision limits cancellation in the central difference.
    field.to(dtype=torch.float64)
    x64 = z.to(torch.float64)
    direction = x64.roll(1, dims=-1) / 3
    for index, schedule in enumerate(schedules):
        points = schedule.evaluate(np.linspace(0, 1, 513))
        derivatives = transformed_directional_derivative(field, schedule, 0.37, x64, direction)
        step = 1e-5
        finite_difference = (
            transformed_velocity(field, schedule, 0.37 + step, x64 + step * direction)
            - transformed_velocity(field, schedule, 0.37 - step, x64 - step * direction)
        ) / (2 * step)
        relative = rms((derivatives - finite_difference).cpu().numpy()) / rms(
            finite_difference.cpu().numpy())
        endpoint_checks = []
        for t in (0.0, 1.0):
            for value in (transformed_velocity(field, schedule, t, x64),
                          transformed_directional_derivative(field, schedule, t, x64, direction)):
                endpoint_checks.append(bool(torch.isfinite(value).all()))
        checks.append({
            "schedule": index, "theta": schedule.theta, "derivative_relative_error": relative,
            "endpoint_forward_and_jvp_finite": all(endpoint_checks),
            "schedule_valid": bool(np.all(points.ds > 0) and np.all(points.c > 0)
                                   and np.array_equal(points.s[[0, -1]], [0, 1])
                                   and np.array_equal(points.c[[0, -1]], [1, 1])),
        })
    field.to(dtype=dtype)
    n = max(config["budgets"])
    if reference_probe is None:
        reference, _ = integrate(rk4, identity, n_ref, "reference")
        finer_ref, _ = integrate(rk4, identity, 2 * n_ref, "reference_fine")
        coarse, _ = integrate(euler, identity, n, "euler")
    else:
        with np.load(reference_probe, allow_pickle=False) as cached:
            if not np.array_equal(cached["z"], arrays["z"]):
                raise ValueError("Probe reference has different initial noises.")
            for name in ("reference", "reference_fine", "euler"):
                if cached[name + "_failed"].any():
                    raise ValueError(f"Probe reference contains failed samples: {name}")
                arrays[name], arrays[name + "_failed"] = cached[name], cached[name + "_failed"]
        reference, finer_ref, coarse = (arrays[name] for name in ("reference", "reference_fine", "euler"))
    error_scale = rms(coarse - finer_ref)
    for index, schedule in enumerate(schedules):
        x, w = integrate(leading_dop853, schedule, tolerance, f"aux_{index}", **adaptive_options)
        finer_x, finer_w = integrate(
            leading_dop853, schedule, tolerance / 10, f"aux_fine_{index}", **adaptive_options)
        checks[index].update({
            "endpoint_difference": rms(finer_x - finer_ref),
            "endpoint_difference_over_euler_error": rms(finer_x - finer_ref) / error_scale,
            "auxiliary_w_relative_error": rms(w - finer_w) / rms(finer_w),
            "auxiliary_J_relative_error": abs(rms(w)**2 / rms(finer_w)**2 - 1),
            "coarse_augmented_endpoint_difference": rms(x - finer_ref),
        })
    batch = noise(config, "probe", config["batch_size"], device, dtype)
    _, _, _, aux_cost = evaluate(
        leading_dop853, field, identity, batch, tolerance, len(batch), **adaptive_options)
    _, _, _, euler_cost = evaluate(euler, field, identity, batch, n, len(batch))
    costs.extend([{"task": "profile_lead", **aux_cost}, {"task": "profile_euler", **euler_cost}])
    forward_seconds = euler_cost["seconds"] / n
    projections = {
        "full": projected_seconds(config, aux_cost["seconds"], forward_seconds),
        "exploratory": projected_seconds(
            {**config, **config["exploratory"]}, aux_cost["seconds"], forward_seconds),
    }
    ref_ratio = rms(reference - finer_ref) / error_scale
    passed = (
        all(cost["failed_samples"] == 0 for cost in costs)
        and ref_ratio <= config["reference_relative_tolerance"]
        and all(row["schedule_valid"] and row["endpoint_forward_and_jvp_finite"]
                and row["derivative_relative_error"] <= config["derivative_relative_tolerance"]
                and row["endpoint_difference_over_euler_error"] <= config["reference_relative_tolerance"]
                and max(row["auxiliary_w_relative_error"], row["auxiliary_J_relative_error"])
                <= config["auxiliary_relative_tolerance"] for row in checks)
    )
    scale = next((name for name, seconds in projections.items()
                  if seconds <= config["max_projected_seconds"]), None)
    write_csv(output / "costs.csv", costs)
    np.savez_compressed(output / "raw" / "probe.npz", **arrays)
    status = {
        "passed": passed, "recommended_scale": scale, "checks": checks,
        "reference_difference": rms(reference - finer_ref), "euler_error_at_max_nfe": error_scale,
        "reference_difference_over_euler_error": ref_ratio, "projected_seconds": projections,
    }
    write_json(output / "feasibility.json", status)
    print(status, flush=True)
    return passed and scale is not None


def compare(config, field, device, dtype, output, dataset):
    from experiments.ac32_figures import plot_figures

    identity = Schedule([0] * 4)
    theta = np.vstack((np.zeros((1, 4)), sobol_candidates(config)))
    schedules = [Schedule(row) for row in theta]
    budgets = config["budgets"]
    batch_size = config["batch_size"]
    ref_steps, tolerance = config["reference_steps"], config["auxiliary_rtol"]
    costs, trace, arrays = [], [], {"theta": theta}
    write_json(output / "candidates.json", theta.tolist())

    def integrate(solver, candidate, z, steps, split, purpose, **kwargs):
        endpoint, w, failed, cost = evaluate(
            solver, field, schedules[candidate], z, steps, batch_size, **kwargs)
        costs.append({"split": split, "purpose": purpose, "candidate": candidate, **cost})
        key = f"{split}_{purpose}_{candidate}_{steps}"
        arrays[key + "_failed"] = failed
        if w is not None:
            arrays[key + "_w"] = w
        return endpoint, w, failed

    def reference(split, z, steps):
        endpoint, _, failed = integrate(rk4, 0, z, steps, split, "reference")
        arrays[f"{split}_reference_{steps}"] = endpoint
        return endpoint, failed

    def score(split, candidate, z, target, nfe, resolution):
        if nfe is None:
            _, vector, failed = integrate(
                leading_dop853, candidate, z, resolution, split, "LEAD",
                max_step=config["auxiliary_max_step"])
        else:
            ref, ref_failed = target
            endpoint, _, failed = integrate(euler, candidate, z, nfe, split, "DIRECT_N")
            vector = endpoint - ref
            failed |= ref_failed
        squared = per_sample_mse(vector)
        squared[failed] = np.nan
        arrays[f"{split}_score_{candidate}_{nfe}_{resolution}"] = squared
        value = float(squared.mean()) if np.isfinite(squared).all() else None
        trace.append({"split": split, "candidate": candidate, "nfe": nfe,
                      "criterion": "J" if nfe is None else "F_N",
                      "steps": nfe, "rtol": resolution if nfe is None else None,
                      "score": value, "failure_count": int((~np.isfinite(squared)).sum())})
        write_csv(output / "candidate_scores.csv", trace)
        write_csv(output / "costs.csv", costs)
        if nfe is None:
            print(f"{split} LEAD candidate {candidate} at rtol={resolution}: {value}", flush=True)
        return value if value is not None else math.inf

    def flush_arrays():
        temporary = output / "raw" / "arrays.partial.npz"
        np.savez_compressed(temporary, **arrays)
        temporary.replace(output / "raw" / "arrays.npz")

    criteria = [None, *budgets]
    def make_split(split):
        z = noise(config, split, config["counts"][split], device, dtype)
        arrays[split + "_z"] = z.cpu().numpy()
        return z

    cal = make_split("calibration")
    val = make_split("validation")
    cal_ref = reference("calibration", cal, ref_steps)
    val_ref = reference("validation", val, ref_steps)
    shortlisted = {}
    for n in criteria:
        resolution = tolerance if n is None else n
        scored = [(score("calibration", c, cal, cal_ref, n, resolution), c)
                  for c in range(len(schedules))]
        shortlisted[n] = sorted({0, *(c for _, c in sorted(scored)[:config["shortlist"]])})
        flush_arrays()

    selected = {}
    for n in criteria:
        resolution = tolerance if n is None else n
        coarse = sorted((score("validation", c, val, val_ref, n, resolution), c)
                        for c in shortlisted[n])
        if not math.isfinite(coarse[0][0]):
            flush_arrays()
            raise RuntimeError(f"No finite validation scores for {n}.")
        chosen = coarse[0][1]
        if n is None:
            fine = sorted((score("validation", c, val, val_ref, n, resolution / 10), c)
                          for c in shortlisted[n])
            coarse_values = dict((c, value) for value, c in coarse)
            refinement = max(abs(value / coarse_values[c] - 1) for value, c in fine
                             if math.isfinite(value) and math.isfinite(coarse_values[c]))
            if (fine[0][1] != chosen or refinement > config["auxiliary_relative_tolerance"]
                    or any(math.isfinite(value) != math.isfinite(coarse_values[c]) for value, c in fine)):
                flush_arrays()
                raise RuntimeError("LEAD validation failed the prespecified refinement gate.")
        selected["LEAD" if n is None else f"DIRECT_{n}"] = chosen
    write_json(output / "selection.json", {
        "shortlists": {str(n): shortlist for n, shortlist in shortlisted.items()},
        "selected": selected, "theta": {method: theta[c].tolist() for method, c in selected.items()},
    })
    flush_arrays()

    # The test split is instantiated only after selection and its manifest are frozen.
    test = make_split("test")
    test_ref, ref_failed = reference("test", test, ref_steps)
    fine_ref, fine_failed = reference("test_refinement", test[:config["probe_samples"]], 2 * ref_steps)
    ref_difference = rms(test_ref[:len(fine_ref)] - fine_ref)
    methods = ("ORIGINAL", "LEAD", "DIRECT_N", "DIRECT16_TRANSFER")
    indices = rng(config, "bootstrap").integers(
        len(test), size=(config["bootstrap_replicates"], len(test)))
    arrays["bootstrap_indices"] = indices
    endpoints, rows, contrasts = {}, [], []

    for n in budgets:
        candidates = (0, selected["LEAD"], selected[f"DIRECT_{n}"], selected["DIRECT_16"])
        errors = {}
        for method, candidate in zip(methods, candidates, strict=True):
            key = f"test_{method}_{n}"
            endpoint, _, failed = integrate(euler, candidate, test, n, "test", method)
            endpoints[method, n] = endpoint
            delta = endpoint - test_ref
            squared = per_sample_mse(delta)
            failed |= ref_failed | ~np.isfinite(squared)
            squared[failed] = np.nan
            arrays[key] = endpoint
            arrays[key + "_error"] = delta
            arrays[key + "_failed"] = failed
            errors[method] = squared
            rows.append({
                "method": method, "nfe": n, "candidate": candidate,
                "rmse": float(np.sqrt(squared.mean())) if not failed.any() else None,
                "mse": float(squared.mean()) if not failed.any() else None,
                "failed_samples": int(failed.sum()), "online_seconds": costs[-1]["seconds"],
            })
        for baseline in ("ORIGINAL", "DIRECT_N", "DIRECT16_TRANSFER"):
            lead, other = errors["LEAD"], errors[baseline]
            if np.isfinite(lead).all() and np.isfinite(other).all():
                draws = np.sqrt(lead[indices].mean(axis=1)) - np.sqrt(other[indices].mean(axis=1))
                delta = float(np.sqrt(lead.mean()) - np.sqrt(other.mean()))
                low, high = np.quantile(draws, [0.025, 0.975])
                contrasts.append({"nfe": n, "contrast": f"LEAD minus {baseline}",
                                  "rmse_difference": delta, "ci_low": low, "ci_high": high})
    flush_arrays()
    write_csv(output / "summary.csv", rows)
    if contrasts:
        write_csv(output / "paired_contrasts.csv", contrasts)
    write_csv(output / "costs.csv", costs)
    min_rmse = min((row["rmse"] for row in rows if row["rmse"] is not None), default=0)
    ref_passed = (not fine_failed.any() and not ref_failed.any()
                  and ref_difference <= config["reference_relative_tolerance"] * min_rmse)
    write_json(output / "test_status.json", {
        "reference_refinement_passed": bool(ref_passed), "reference_difference": ref_difference,
        "reference_probe_size": len(fine_ref), "minimum_reported_rmse": min_rmse,
        "failed_method_samples": sum(row["failed_samples"] for row in rows),
    })
    if ref_passed:
        plot_figures(output, rows, test_ref, endpoints, dataset)
    return bool(ref_passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", "compare"))
    parser.add_argument("--config", type=Path, default=Path("configs/ac32.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gate", type=Path, help="Feasibility output directory for compare")
    parser.add_argument("--reference-probe", type=Path, help="Reuse a probe's verified reference arrays")
    parser.add_argument("--dataset", type=Path, help="Verified Zenodo 32-grid NPY for optional plot")
    parser.add_argument("--device", help="Override the configured cpu or cuda device")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.device is not None:
        config["device"] = args.device
    device, dtype = torch.device(config["device"]), getattr(torch, config["dtype"])
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    output = args.output
    (output / "raw").mkdir(parents=True, exist_ok=False)
    sources = (Path(__file__), ROOT / "experiments/ac32_figures.py",
               *(ROOT / "src/flow_schedule" / f"{name}.py"
                 for name in ("allen_cahn", "schedule", "protocol")))
    source_hashes = {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in sources}
    upstream, checkpoint = Path(config["upstream"]), Path(config["checkpoint"])
    release_path = Path(config["zenodo_metadata"])
    release = json.loads(release_path.read_text(encoding="utf-8"))
    manifest = {
        "stage": args.stage, "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "numerical_environment": {name: os.environ.get(name) for name in
                                  ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG")},
        "versions": {name: metadata.version(name) for name in
                     ("torch", "numpy", "scipy", "matplotlib", "PyYAML", "einops", "tqdm")},
        "config_sha256": sha256_file(args.config), "source_sha256": source_hashes,
        "upstream_git_head": git_head(upstream.resolve().parents[1]),
        "upstream_sha256": sha256_file(upstream),
        "zenodo_record": release["doi"], "zenodo_metadata_sha256": sha256_file(release_path),
        "license": release["metadata"]["license"]["id"],
        "checkpoint": published_file(checkpoint, release),
        "stream_seed_tuples": {name: seed_tuple(config, name) for name in config["streams"]},
    }
    if args.stage == "compare":
        if args.gate is None:
            parser.error("compare requires --gate")
        gate_path = args.gate / "feasibility.json"
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        previous = json.loads((args.gate / "run_manifest.json").read_text(encoding="utf-8"))
        input_keys = ("checkpoint", "upstream_sha256", "source_sha256", "config_sha256", "versions",
                      "numerical_environment")
        probe_config = yaml.safe_load((args.gate / "config.yaml").read_text(encoding="utf-8"))
        if (not previous["passed"] or not gate["passed"] or not gate["recommended_scale"]
                or probe_config != config
                or any(previous[key] != manifest[key] for key in input_keys)):
            parser.error("A passing probe with identical toolchain, inputs and config is required.")
        manifest["gate_sha256"] = sha256_file(gate_path)
        manifest["scale"] = gate["recommended_scale"]
        if manifest["scale"] == "exploratory":
            config.update(config["exploratory"])
    reference_probe = None
    if args.reference_probe is not None:
        prior = args.reference_probe
        prior_config = yaml.safe_load((prior / "config.yaml").read_text(encoding="utf-8"))
        prior_manifest = json.loads((prior / "run_manifest.json").read_text(encoding="utf-8"))
        prior_status = json.loads((prior / "feasibility.json").read_text(encoding="utf-8"))
        same = ("master_seed", "streams", "probe_samples", "reference_steps", "budgets",
                "device", "dtype", "threads")
        if (args.stage != "probe" or any(prior_config[key] != config[key] for key in same)
                or any(prior_manifest[key] != manifest[key]
                       for key in ("checkpoint", "upstream_sha256", "versions"))
                or prior_status["reference_difference_over_euler_error"]
                > config["reference_relative_tolerance"]):
            parser.error("Reused reference must match the verified inputs and numerical settings.")
        reference_probe = prior / "raw" / "probe.npz"
        manifest["reference_probe_arrays_sha256"] = sha256_file(reference_probe)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    write_json(output / "run_manifest.json", manifest)
    ok = False
    try:
        with (output / "run.log").open("w", encoding="utf-8", buffering=1) as log:
            with redirect_stdout(log), redirect_stderr(log):
                try:
                    dataset = None
                    if args.dataset is not None:
                        manifest["dataset"] = published_file(args.dataset, release)
                        dataset = np.load(args.dataset, mmap_mode="r", allow_pickle=False)[..., :32]
                    field = load_velocity(upstream, checkpoint, device=device, dtype=dtype)
                    if args.stage == "probe":
                        ok = probe(config, field, device, dtype, output, reference_probe)
                    else:
                        ok = compare(config, field, device, dtype, output, dataset)
                except Exception:
                    traceback.print_exc()
                    raise
    finally:
        manifest["passed"] = ok
        manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            import psutil
            info = psutil.Process().memory_info()
            manifest["process_peak_rss_bytes"] = getattr(info, "peak_wset", None)
        except ImportError:
            pass
        write_json(output / "run_manifest.json", manifest)
    print(f"{args.stage} passed={ok}. Artifacts: {output}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
