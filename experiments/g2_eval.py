"""Evaluate frozen GMM schedules and report paired finite-budget results."""

from csv import DictReader
import logging
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr

from experiments.artifacts import atomic_json, atomic_npz, read_json
from experiments.plot_style import METHOD_COLORS as COLORS
from flow_schedule.gmm import GMM
from flow_schedule.objectives import euler
from flow_schedule.protocol import rng, seed_tuple, sha256_file, write_csv
from flow_schedule.schedule import Schedule


LOGGER = logging.getLogger(__name__)
METHODS = ("ORIGINAL", "LIP", "BOUND", "LEAD", "DIRECT_N", "DIRECT16_TRANSFER", "LEAD_TIME")
TIMING_BATCH = 256
TIMING_REPEATS = 5
DENSITY_BUDGETS = (8, 32)
DIRECTIONS = np.column_stack((np.cos(np.arange(128) * np.pi / 128),
                              np.sin(np.arange(128) * np.pi / 128)))


def _bootstrap_counts(config, sample_count):
    """Use one common set of draws across all test methods, budgets and repeats."""
    generator = rng(config, "bootstrap", repeat=0)
    replicates = config["ranking"]["bootstrap_resamples"]
    counts = np.empty((replicates, sample_count), dtype=np.uint16)
    for i in range(replicates):
        draws = generator.integers(sample_count, size=sample_count)
        counts[i] = np.bincount(draws, minlength=sample_count)
    return counts


def paired_statistics(squared, original_squared, counts, confidence=0.95):
    """Percentile intervals for RMSE and shared-noise improvement over identity."""
    rmse = float(np.sqrt(squared.mean()))
    original_rmse = float(np.sqrt(original_squared.mean()))
    resampled_rmse = np.sqrt((counts @ squared) / len(squared))
    resampled_original = np.sqrt((counts @ original_squared) / len(squared))
    quantiles = [(1 - confidence) / 2, (1 + confidence) / 2]

    def interval(values):
        return [float(value) for value in np.quantile(values, quantiles)]

    rmse_low, rmse_high = interval(resampled_rmse)
    delta_low, delta_high = interval(resampled_original - resampled_rmse)
    result = {
        "F_N": float(squared.mean()),
        "rmse": rmse,
        "rmse_ci_low": rmse_low,
        "rmse_ci_high": rmse_high,
        "rmse_improvement": original_rmse - rmse,
        "rmse_improvement_ci_low": delta_low,
        "rmse_improvement_ci_high": delta_high,
        "improvement_percent": None,
        "improvement_percent_ci_low": None,
        "improvement_percent_ci_high": None,
    }
    if original_rmse > 0 and np.all(resampled_original > 0):
        gain = 100 * (1 - rmse / original_rmse)
        gain_low, gain_high = interval(100 * (1 - resampled_rmse / resampled_original))
        result.update(improvement_percent=gain, improvement_percent_ci_low=gain_low,
                      improvement_percent_ci_high=gain_high)
    return result


def sorted_projections(points):
    """Equal deterministic angles on [0, pi) with one sort per projection."""
    projections = points[:, [0]] * DIRECTIONS[:, 0] + points[:, [1]] * DIRECTIONS[:, 1]
    projections.sort(axis=0)
    return projections


def distribution_metrics(points, sorted_target, model):
    if len(points) != len(sorted_target):
        raise ValueError("The predeclared empirical sliced W2 uses equal sample counts")
    projected_delta = sorted_projections(points) - sorted_target
    right_probability = float(np.mean(points[:, 0] > 0))
    population_right = float(model.p * ndtr(model.rho) + (1 - model.p) * ndtr(-model.rho))
    population_mean = (2 * model.p - 1) * model.rho
    population_variance = 1 + 4 * model.p * (1 - model.p) * model.rho**2
    mean = points.mean(axis=0)
    variance = points.var(axis=0)
    return {
        "sliced_w2": float(np.sqrt(np.mean(projected_delta**2))),
        "right_probability": right_probability,
        "population_right_probability": population_right,
        "right_probability_error": right_probability - population_right,
        "absolute_right_probability_error": abs(right_probability - population_right),
        "mean_parallel": float(mean[0]),
        "mean_perpendicular": float(mean[1]),
        "variance_parallel": float(variance[0]),
        "variance_perpendicular": float(variance[1]),
        "mean_parallel_error": float(mean[0] - population_mean),
        "mean_perpendicular_error": float(mean[1]),
        "variance_parallel_error": float(variance[0] - population_variance),
        "variance_perpendicular_error": float(variance[1] - 1),
    }


def _common_test(config, output_dir, model):
    test_dir = output_dir / "g2_test"
    raw_dir = test_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    data_path = raw_dir / "samples.npz"
    meta_path = test_dir / "settings.json"
    count = config["formal"]["test_samples"]
    target_count = config["formal"]["target_samples"]
    numerics = config["numerics"]
    expected = {
        "case": config["case"],
        "test_samples": count,
        "target_samples": target_count,
        "reference_xtol": numerics["reference_refined_xtol"],
        "reference_rtol": numerics["reference_refined_rtol"],
        "bootstrap_samples": config["ranking"]["bootstrap_resamples"],
        "bootstrap_ci": config["ranking"]["bootstrap_ci"],
        "seed_tuples": {purpose: seed_tuple(config, purpose)
                        for purpose in ("final_test", "target", "bootstrap")},
    }
    if meta_path.exists():
        metadata = read_json(meta_path)
        if (any(metadata[k] != val for k, val in expected.items())
                or metadata["samples_sha256"] != sha256_file(data_path)):
            raise ValueError("G2 common test cache differs from the frozen test settings or hash")
        if not (test_dir / "reference_distribution.csv").is_file():
            raise ValueError("G2 common test cache is missing the exact-reference metrics")
        with np.load(data_path) as arrays:
            return tuple(arrays[key] for key in ("noise", "reference", "target", "bootstrap_counts")), metadata

    started = perf_counter()
    noise = rng(config, "final_test").standard_normal((count, 2))
    target = model.target_samples(rng(config, "target"), target_count)
    sampling_seconds = perf_counter() - started
    started = perf_counter()
    reference = model.quantile(
        1.0, noise, xtol=expected["reference_xtol"], rtol=expected["reference_rtol"],
    )
    reference_seconds = perf_counter() - started
    started = perf_counter()
    counts = _bootstrap_counts(config, count)
    bootstrap_seconds = perf_counter() - started
    arrays = {"noise": noise, "reference": reference, "target": target, "bootstrap_counts": counts}
    started = perf_counter()
    atomic_npz(data_path, compressed=True, **arrays)
    cache_seconds = perf_counter() - started
    metadata = {
        **expected, "samples_sha256": sha256_file(data_path),
        "sampling_seconds": sampling_seconds, "reference_seconds": reference_seconds,
        "bootstrap_preparation_seconds": bootstrap_seconds, "cache_write_seconds": cache_seconds,
        "sliced_w2_directions": 128, "variance_ddof": 0,
        "distribution_summary": "Point estimates with the empirical exact-reference sliced W2 floor.",
    }
    write_csv(test_dir / "reference_distribution.csv", [
        {"sampler": "EXACT_REFERENCE", **distribution_metrics(reference, sorted_projections(target), model)}
    ])
    atomic_json(meta_path, metadata)
    return tuple(arrays.values()), metadata


def _selected_key(method, n_steps):
    return f"DIRECT_N:{n_steps}" if method == "DIRECT_N" else method


def _record_name(method, n_steps):
    return f"{method}_N{n_steps:03d}"


def run_g2_eval(config, output_dir, repeat):
    """Resume per-method/per-budget held-out evaluation from frozen fit selections."""
    model = GMM(p=config["case"]["p"], rho=config["case"]["rho"])
    output_dir = Path(output_dir)
    repeat_dir = output_dir / f"repeat_{repeat}"
    selection_path = repeat_dir / "selected_schedules.json"
    selection = read_json(selection_path)
    if selection["repeat"] != repeat:
        raise ValueError("G2 repeat does not match the frozen selection")
    schedules = selection["schedules"]
    selection_hash = sha256_file(selection_path)
    output = repeat_dir / "evaluation"
    records_dir = output / "records"
    raw_dir = output / "raw"
    records_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    (noise, reference, target, bootstrap_counts), test_settings = _common_test(config, output_dir, model)
    counts = bootstrap_counts.astype(np.float64)
    sorted_target = sorted_projections(target)
    diagnostic_scale = np.maximum(1, np.maximum(np.linalg.norm(noise, axis=1), np.linalg.norm(reference, axis=1)))
    time_batch = noise[:TIMING_BATCH]
    rows = []

    for n_steps in config["formal"]["n_steps"]:
        original_squared = None
        for method in METHODS:
            key = _selected_key(method, n_steps)
            selected = schedules[key]
            stem = _record_name(method, n_steps)
            metadata_path = records_dir / (stem + ".json")
            paired_path = raw_dir / (stem + ".npz")
            if metadata_path.exists():
                row = read_json(metadata_path)
                if row["selection_sha256"] != selection_hash or row["test_sha256"] != test_settings["samples_sha256"]:
                    raise ValueError(f"Stored {stem} belongs to another G2 selection/test cache")
                if row["actual_nfe"] is not None and row["raw_sha256"] != sha256_file(paired_path):
                    raise ValueError(f"Stored {stem} raw arrays failed hash verification")
                if method == "ORIGINAL":
                    with np.load(paired_path) as archive:
                        if not archive["failed"].any():
                            original_squared = archive["squared_error"]
                rows.append(row)
                continue

            row = {
                "case": config["case"]["id"], "repeat": repeat, "method": method,
                "requested_nfe": n_steps, "actual_nfe": None, "optimization_n": selected["n_steps"],
                "selected_restart": selected.get("restart"),
                "selection_status": selected.get("selection_status"),
                "objective_resolution_passed": selected.get("objective_resolution_passed"),
                "validation_objective": selected.get("validation_objective"),
                "offline_fit_seconds": selected.get("offline_fit_seconds"),
                "test_samples": len(noise), "selection_sha256": selection_hash,
                "test_sha256": test_settings["samples_sha256"], "raw_sha256": None,
                "status": ("infeasible_schedule" if selected.get("selection_status") == "infeasible_schedule"
                           else "missing_fit"),
            }
            theta = selected["theta"]
            if theta is not None and row["status"] != "infeasible_schedule":
                order = config["schedule"]["quadrature"]
                schedule = Schedule(theta, order=order)
                started = perf_counter()
                result = euler(model, schedule, noise, n_steps)
                full_batch_seconds = perf_counter() - started
                if result.nfe != n_steps:
                    raise RuntimeError(f"{method} produced {result.nfe} NFE for {n_steps} updates")
                euler(model, schedule, time_batch, n_steps)
                timings = []
                for _ in range(TIMING_REPEATS):
                    started = perf_counter()
                    online = euler(model, schedule, time_batch, n_steps)
                    timings.append(perf_counter() - started)
                    if online.nfe != n_steps:
                        raise RuntimeError(f"{stem} violated online NFE")
                error = result.endpoint - reference
                with np.errstate(over="ignore", invalid="ignore"):
                    squared = np.sum(error**2, axis=-1)
                failed = result.nonfinite | ~np.isfinite(squared)
                large = result.max_norm > config["numerics"]["max_norm_factor"] * diagnostic_scale
                row.update(
                    actual_nfe=result.nfe, u1=theta[0], u2=theta[1], v1=theta[2], v2=theta[3],
                    nonfinite_count=int(failed.sum()), nonfinite_fraction=float(failed.mean()),
                    large_count=int(large.sum()), large_fraction=float(large.mean()),
                    full_test_batch_seconds=full_batch_seconds, timing_batch_size=len(time_batch),
                    online_median_seconds=float(np.median(timings)),
                    online_min_seconds=min(timings), online_max_seconds=max(timings),
                    online_samples_per_second=float(len(time_batch) / np.median(timings)),
                )
                if method == "ORIGINAL" and not np.any(failed):
                    original_squared = squared
                if np.any(failed):
                    row["status"] = "nonfinite"
                else:
                    row["status"] = ("unresolved_objective_precision"
                                     if selected.get("objective_resolution_passed") is False else "ok")
                    started = perf_counter()
                    if original_squared is None:
                        rmse_boot = np.sqrt(counts @ squared / len(squared))
                        confidence = test_settings["bootstrap_ci"]
                        lo, hi = np.quantile(rmse_boot, [(1 - confidence) / 2, (1 + confidence) / 2])
                        row.update(F_N=float(squared.mean()), rmse=float(np.sqrt(squared.mean())),
                                   rmse_ci_low=float(lo), rmse_ci_high=float(hi))
                    else:
                        row.update(paired_statistics(squared, original_squared, counts, test_settings["bootstrap_ci"]))
                    row["paired_metrics_seconds"] = perf_counter() - started
                    started = perf_counter()
                    row.update(distribution_metrics(result.endpoint, sorted_target, model))
                    row["distribution_metrics_seconds"] = perf_counter() - started
                atomic_npz(paired_path, compressed=True, theta=theta, endpoint=result.endpoint,
                           error=error, squared_error=squared, failed=failed, large=large,
                           max_norm=result.max_norm, online_seconds=timings)
                row["raw_sha256"] = sha256_file(paired_path)
            atomic_json(metadata_path, row)
            rows.append(row)
        write_csv(output / "metrics.csv", rows)
        LOGGER.info("G2 repeat %d, NFE %d: all seven evaluation records saved.", repeat, n_steps)

    atomic_json(output / "status.json", {
        "repeat": repeat, "records": len(rows), "selection_sha256": selection_hash,
        "test_sha256": test_settings["samples_sha256"],
        "flagged_records": sum(row["status"] != "ok" for row in rows),
    })
    return rows


def _save(fig, output, name):
    for extension in ("pdf", "png"):
        fig.savefig(output / f"{name}.{extension}", dpi=220)
    plt.close(fig)


def _summary(rows):
    fields = (
        "F_N", "rmse", "improvement_percent", "sliced_w2", "right_probability_error",
        "mean_parallel", "mean_perpendicular", "variance_parallel", "variance_perpendicular",
        "online_median_seconds", "offline_fit_seconds",
    )
    result = []
    budgets = sorted({row["requested_nfe"] for row in rows})
    for method in METHODS:
        for n_steps in budgets:
            subset = [row for row in rows if row["method"] == method and row["requested_nfe"] == n_steps]
            entry = {
                "method": method, "NFE": n_steps, "repeats": len(subset),
                "flagged_repeats": sum(row["status"] != "ok" for row in subset),
                "nonfinite_repeats": sum(row["status"] == "nonfinite" for row in subset),
            }
            for field in fields:
                available = [row[field] for row in subset if row.get(field) is not None]
                for suffix, stat in (("mean", np.mean), ("min", np.min), ("max", np.max)):
                    entry[f"{field}_{suffix}"] = float(stat(available)) if available else None
            result.append(entry)
    return result


def _performance_figures(output, summary, reference_floor, case_id):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), layout="constrained")
    for axis, metric, ylabel in zip(axes, ("rmse", "sliced_w2"),
                                   ("Paired endpoint RMSE", "Empirical sliced W2")):
        for method in METHODS:
            entries = [row for row in summary if row["method"] == method]
            n = np.array([row["NFE"] for row in entries])
            mean = np.array([row[f"{metric}_mean"] for row in entries], dtype=np.float64)
            bounds = [[row[f"{metric}_{stat}"] for row in entries] for stat in ("min", "max")]
            lower, upper = np.array(bounds, dtype=np.float64)
            axis.plot(n, mean, "o-", color=COLORS[method], label=method, markersize=3)
            axis.fill_between(n, lower, upper, color=COLORS[method], alpha=0.12)
        if metric == "sliced_w2":
            axis.axhline(reference_floor, linestyle="--", color="black", label="Exact reference")
        axis.set_xscale("log", base=2)
        axis.set(yscale="log", xlabel="Online NFE", ylabel=ylabel)
        axis.set_xticks(n, [str(value) for value in n])
        axis.grid(alpha=0.22)
    axes[1].legend(fontsize=7)
    fig.suptitle(f"{case_id} G2 | lines: calibration mean, bands: calibration range")
    _save(fig, output, "g2_performance")


def _paired_figure(output, rows, case_id):
    repeats = sorted({row["repeat"] for row in rows})
    fig, axes = plt.subplots(1, len(repeats), figsize=(4.2 * len(repeats), 4.3), squeeze=False,
                             sharey=True, layout="constrained")
    for axis, repeat in zip(axes.flat, repeats):
        for method in METHODS:
            entries = [row for row in rows if row["repeat"] == repeat and row["method"] == method]
            n = np.array([row["requested_nfe"] for row in entries])
            num = np.array([[row.get(key) for row in entries] for key in
                            ("improvement_percent", "improvement_percent_ci_low", "improvement_percent_ci_high")],
                           dtype=np.float64)
            axis.plot(n, num[0], "o-", markersize=3, color=COLORS[method], label=method)
            axis.fill_between(n, num[1], num[2], color=COLORS[method], alpha=0.11)
        axis.set_xscale("log", base=2)
        axis.set_xticks(n, [str(value) for value in n])
        axis.set(xlabel="Online NFE", title=f"Calibration repeat {repeat}")
        axis.grid(alpha=0.22)
    axes[0, 0].set_ylabel("Paired RMSE improvement vs. ORIGINAL (%)")
    axes[0, -1].legend(fontsize=7)
    fig.suptitle(f"{case_id} G2 | paired 95% test bootstrap intervals")
    _save(fig, output, "g2_paired_improvement")


def _schedule_figure(config, output_dir, output, repeat=0):
    selections = read_json(output_dir / f"repeat_{repeat}" / "selected_schedules.json")["schedules"]
    t = np.linspace(0, 1, 401)
    nodes = np.arange(17) / 16
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    samples, node_rows = [], []
    for method in METHODS:
        selection = selections[_selected_key(method, 16)]
        theta = selection["theta"]
        if theta is None:
            continue
        schedule = Schedule(theta, order=config["schedule"]["quadrature"])
        value = schedule.evaluate(t)
        base_nodes = schedule.evaluate(nodes).s
        for ax, data, label in zip(axes.flat, (value.s, value.c, value.ds, base_nodes),
                                   ("Base time s(t)", "Scale c(t)", "Time derivative s'(t)", "Euler base-time nodes")):
            x = nodes if len(data) == len(nodes) else t
            ax.plot(x, data, "o-" if len(data) == len(nodes) else "-", markersize=2,
                    color=COLORS[method], label=method)
            ax.set(xlabel="Transformed time t", ylabel=label)
            ax.grid(alpha=0.22)
        samples.extend({"method": method, "repeat": repeat, "optimization_n": selection["n_steps"],
                        "t": float(tt), "s": float(s), "c": float(c), "ds": float(ds)}
                       for tt, s, c, ds in zip(t, value.s, value.c, value.ds))
        node_rows.extend({"method": method, "repeat": repeat, "node": k, "t": float(tt), "s": float(s)}
                         for k, (tt, s) in enumerate(zip(nodes, base_nodes)))
    axes[0, 1].legend(fontsize=8)
    fig.suptitle(f"{config['case']['id']} selected schedules | calibration repeat {repeat}, NFE 16")
    _save(fig, output, "g2_schedules_n16")
    write_csv(output / "schedule_curves_n16.csv", samples)
    write_csv(output / "schedule_nodes_n16.csv", node_rows)


def _density_figure(config, output_dir, output, repeat=0):
    common = output_dir / "g2_test" / "raw" / "samples.npz"
    directory = output_dir / f"repeat_{repeat}" / "evaluation" / "raw"
    with np.load(common) as archive:
        reference = archive["reference"][:, 0]
        target = archive["target"][:, 0]
    extent = config["case"]["rho"] + 5
    edges = np.linspace(-extent, extent, 81)
    histogram_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained", sharey=True)
    for axis, n_steps in zip(axes, DENSITY_BUDGETS):
        series = {"EXACT_REFERENCE": reference, "INDEPENDENT_TARGET": target}
        for method in METHODS:
            path = directory / (_record_name(method, n_steps) + ".npz")
            if path.exists():
                with np.load(path) as archive:
                    if not np.any(archive["failed"]):
                        series[method] = archive["endpoint"][:, 0]
        for method, values in series.items():
            mass = np.histogram(values, bins=edges)[0] / len(values)
            density = mass / np.diff(edges)
            color = COLORS.get(method, "black")
            line_style = {"EXACT_REFERENCE": "--", "INDEPENDENT_TARGET": ":"}.get(method, "-")
            axis.stairs(density, edges, color=color, linestyle=line_style, label=method)
            histogram_rows.extend({
                "repeat": repeat, "NFE": n_steps, "method": method, "left": left, "right": right,
                "density": float(height), "out_of_range_fraction": float(1 - mass.sum()),
            } for left, right, height in zip(edges[:-1], edges[1:], density))
        axis.set(xlabel="Projection on the mixture axis", title=f"NFE {n_steps}", xlim=(-extent, extent))
        axis.grid(alpha=0.22)
    axes[0].set_ylabel("Empirical density")
    axes[1].legend(fontsize=7)
    fig.suptitle(f"{config['case']['id']} projected distributions | calibration repeat {repeat}")
    _save(fig, output, "g2_projected_density")
    write_csv(output / "projected_histogram.csv", histogram_rows)


def _report_validation_choices(output_dir, output, rows, repeats):
    """Join frozen validation choices with their held-out outcomes for reporting."""
    lookup = {(row["repeat"], row["requested_nfe"], row["method"]): row for row in rows}
    choices = []
    for repeat in repeats:
        directory = output_dir / f"repeat_{repeat}"
        path = directory / "validation_selection.csv"
        frozen_hash = read_json(directory / "selected_schedules.json")["practical_selection_sha256"]
        if sha256_file(path) != frozen_hash:
            raise ValueError(f"Validation choices for repeat {repeat} differ from the pre-test freeze.")
        with path.open(newline="", encoding="utf-8") as stream:
            for frozen in DictReader(stream):
                n_steps = int(frozen["n_steps"])
                test = lookup.get((repeat, n_steps, frozen["selected_method"]), {})
                choices.append({
                    **frozen, "method": "VALID_SELECT_N",
                    "frozen_selection_sha256": frozen_hash,
                    "heldout_status": test.get("status"), "heldout_f_n": test.get("F_N"),
                    "heldout_rmse": test.get("rmse"),
                    "heldout_improvement_percent": test.get("improvement_percent"),
                })
    write_csv(output / "validation_selection.csv", choices)


def _report_lead_contrasts(output_dir, output, rows, repeats, budgets, confidence):
    """Reuse the fixed test bootstrap for comparisons to the direct and scalar baselines."""
    with np.load(output_dir / "g2_test" / "raw" / "samples.npz") as archive:
        counts = archive["bootstrap_counts"].astype(np.float64)
    by_key = {(row["repeat"], row["requested_nfe"], row["method"]): row for row in rows}
    contrasts = []
    for repeat in repeats:
        raw = output_dir / f"repeat_{repeat}" / "evaluation" / "raw"
        for budget in budgets:
            lead = by_key[repeat, budget, "LEAD"]
            for baseline in ("DIRECT_N", "DIRECT16_TRANSFER", "BOUND"):
                other = by_key[repeat, budget, baseline]
                row = {"repeat": repeat, "NFE": budget, "baseline": baseline, "LEAD_status": lead["status"],
                       "baseline_status": other["status"]}
                if "F_N" in lead and "F_N" in other:
                    with np.load(raw / (_record_name("LEAD", budget) + ".npz")) as left, np.load(
                        raw / (_record_name(baseline, budget) + ".npz")
                    ) as right:
                        stats = paired_statistics(left["squared_error"], right["squared_error"], counts, confidence)
                    for field in ("rmse_improvement", "rmse_improvement_ci_low", "rmse_improvement_ci_high",
                                  "improvement_percent", "improvement_percent_ci_low", "improvement_percent_ci_high"):
                        row[field] = stats[field]
                contrasts.append(row)
    write_csv(output / "lead_paired_contrasts.csv", contrasts)


def _report_costs(output_dir, output, rows, repeats):
    common = read_json(output_dir / "g2_test" / "settings.json")
    setup = [{"phase": "shared_test", "operation": key, "seconds": value}
             for key, value in common.items() if key.endswith("_seconds")]
    reuse = []
    calibration_keys = ("offline_fit_seconds", "offline_validation_seconds",
                        "offline_numerical_check_seconds")
    for repeat in repeats:
        directory = output_dir / f"repeat_{repeat}"
        references = read_json(directory / "split_provenance.json")["reference_seconds"]
        setup.extend({"repeat": repeat, "phase": "shared_calibration_reference",
                      "operation": key, "seconds": value} for key, value in references.items())
        schedules = read_json(directory / "selected_schedules.json")["schedules"]
        for key, record in schedules.items():
            if record.get("reuses") or key == "ORIGINAL":
                continue
            setup.extend({"repeat": repeat, "phase": "calibration", "method": record["method"],
                          "optimization_n": record["n_steps"], "operation": metric,
                          "seconds": record[metric],
                          "objective_calls": record["calls"] if metric == "offline_fit_seconds" else None}
                         for metric in calibration_keys)

        direct_fits = [record for record in schedules.values() if record["method"] == "DIRECT_N"]
        lead = schedules["LEAD"]
        direct_16 = schedules["DIRECT_N:16"]
        reuse.append({
            "repeat": repeat,
            "LEAD_fit_seconds": lead["offline_fit_seconds"],
            "DIRECT_all_budgets_fit_seconds": sum(record["offline_fit_seconds"] for record in direct_fits),
            "DIRECT16_TRANSFER_source_fit_seconds": direct_16["offline_fit_seconds"],
            "DIRECT16_TRANSFER_additional_fit_seconds": 0.0,
            "LEAD_calibration_and_audits_seconds": sum(lead[key] for key in calibration_keys),
            "DIRECT_all_budgets_calibration_and_audits_seconds": sum(
                record[key] for record in direct_fits for key in calibration_keys
            ) + sum(references.values()),
            "DIRECT16_TRANSFER_source_calibration_and_audits_seconds": sum(
                direct_16[key] for key in calibration_keys
            ) + sum(references.values()),
        })
    for row in rows:
        setup.append({
            "repeat": row["repeat"], "phase": "online", "method": row["method"],
            "NFE": row["actual_nfe"], "operation": "batch_median_seconds",
            "seconds": row.get("online_median_seconds"), "batch_size": row.get("timing_batch_size"),
            "samples_per_second": row.get("online_samples_per_second"),
        })
    write_csv(output / "costs.csv", setup)
    write_csv(output / "calibration_reuse_costs.csv", reuse)


def run_g2_report(config, output_dir):
    """Rebuild G2 summaries from completed repeats; leave fit/eval archives intact."""
    output_dir = Path(output_dir)
    output = output_dir / "g2_report"
    output.mkdir(parents=True, exist_ok=True)
    rows, repeats = [], []
    for repeat in range(config["formal"]["repeats"]):
        directory = output_dir / f"repeat_{repeat}" / "evaluation"
        if (directory / "status.json").exists():
            records = [read_json(path) for path in (directory / "records").glob("*.json")]
            expected = len(METHODS) * len(config["formal"]["n_steps"])
            if len(records) != expected:
                raise ValueError(f"Incomplete repeat {repeat} evaluation")
            rows.extend(sorted(records, key=lambda row: (row["requested_nfe"], METHODS.index(row["method"]))))
            repeats.append(repeat)
    if not rows:
        raise ValueError("No completed G2 evaluation repeats to report")
    summary = _summary(rows)
    write_csv(output / "metrics.csv", rows)
    write_csv(output / "summary.csv", summary)
    _report_validation_choices(output_dir, output, rows, repeats)
    _report_lead_contrasts(output_dir, output, rows, repeats, config["formal"]["n_steps"],
                           config["ranking"]["bootstrap_ci"])
    _report_costs(output_dir, output, rows, repeats)
    reference = output_dir / "g2_test" / "reference_distribution.csv"
    with reference.open(newline="", encoding="utf-8") as stream:
        reference_floor = float(next(DictReader(stream))["sliced_w2"])
    _performance_figures(output, summary, reference_floor, config["case"]["id"])
    _paired_figure(output, rows, config["case"]["id"])
    if 0 in repeats:
        _schedule_figure(config, output_dir, output)
        _density_figure(config, output_dir, output)
    atomic_json(output / "status.json", {
        "completed_repeats": repeats, "expected_repeats": config["formal"]["repeats"],
        "rows": len(rows), "flagged_rows": sum(row["status"] != "ok" for row in rows),
    })
    return summary
