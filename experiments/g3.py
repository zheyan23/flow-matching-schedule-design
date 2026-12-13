"""Fixed-bank, resumable ranking diagnostics for the formal GMM-MAIN study."""

import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr

from experiments.artifacts import atomic_json, atomic_npz as _save_npz, read_json as _read_json
from experiments.gmm_utils import _peak_rss_mib
from experiments.plot_style import METHOD_COLORS as COLORS
from flow_schedule.gmm import GMM
from flow_schedule.objectives import bound, euler, leading, lip
from flow_schedule.protocol import rng, seed_tuple, sha256_file, sobol_candidates, write_csv, write_json
from flow_schedule.schedule import Schedule

LOGGER = logging.getLogger(__name__)
OBJECTIVES = ("LEAD", "BOUND", "LIP")
TIME_CHUNK = 128
PAIR_CHUNK = 512


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _assert_frozen(path, content):
    if path.exists():
        if _read_json(path) != content:
            raise RuntimeError(f"Frozen artifact differs from the current inputs: {path}")
    else:
        atomic_json(path, content)
    return sha256_file(path)


def deduplicate(origin_entries, tolerance):
    """Merge parameters in the given order and retain all source records."""
    candidates = []
    for theta, origin in origin_entries:
        theta = np.asarray(theta, dtype=np.float64)
        duplicate = next(
            (candidate for candidate in candidates if np.linalg.norm(theta - candidate["theta"]) < tolerance),
            None,
        )
        if duplicate is None:
            candidates.append({
                "id": f"candidate_{len(candidates):03d}", "theta": theta.tolist(), "origins": [origin],
            })
        else:
            duplicate["origins"].append(origin)
    return candidates


def _freeze_bank(config, output):
    sources = []
    if config["ranking"]["add_identity"]:
        sources.append((np.zeros(4), {"kind": "identity"}))
    sources.extend(
        (theta, {"kind": "sobol", "index": i}) for i, theta in enumerate(sobol_candidates(config))
    )
    omitted = []
    fit_hashes = {}
    expected = [*OBJECTIVES, "LEAD_TIME", *(f"DIRECT_N:{n}" for n in config["formal"]["n_steps"])]
    bounds = config["schedule"]["bounds"]
    for repeat in range(config["formal"]["repeats"]):
        path = output / f"repeat_{repeat}" / "selected_schedules.json"
        fit_hashes[str(path.relative_to(output))] = sha256_file(path)
        fitted = _read_json(path)["schedules"]
        for key in expected:
            fit = fitted[key]
            theta = fit["theta"]
            origin = {
                "kind": "optimized", "repeat": repeat, "method": key,
                "restart": fit["restart"], "objective_resolution_passed": fit["objective_resolution_passed"],
            }
            if theta is None:
                omitted.append({**origin, "selection_status": fit["selection_status"]})
                continue
            theta = np.asarray(theta, dtype=np.float64)
            if theta.shape != (4,) or not np.isfinite(theta).all() or np.any(theta < bounds[0]) or np.any(theta > bounds[1]):
                raise ValueError(f"Inadmissible selected schedule in {path}, method={key}: {theta}")
            sources.append((theta, origin))
    ranking = config["ranking"]
    bank = {
        "sobol_seed": seed_tuple(config, "sobol"),
        "dedup_distance_strictly_below": ranking["dedup_euclidean"],
        "selected_fit_sha256": fit_hashes, "source_count": len(sources),
        "missing_selected_schedules": omitted,
        "candidates": deduplicate(sources, ranking["dedup_euclidean"]),
    }
    path = output / "candidate_bank.json"
    digest = _assert_frozen(path, bank)
    return bank, digest


def bootstrap_weights(generator, samples, replicates):
    """Empirical bootstrap indices represented as normalized sample multiplicities."""
    indices = generator.integers(samples, size=(replicates, samples))
    group_offsets = samples * np.arange(replicates)[:, None]
    counts = np.bincount((indices + group_offsets).ravel(), minlength=replicates * samples)
    return counts.reshape(replicates, samples).astype(np.float64) / samples


def bound_bootstrap(acceleration_squared, time, amplification, resample_weights, chunk=TIME_CHUNK):
    """Recompute the pointwise RMS and outer trapezoid on each shared marginal resample."""
    dt = np.diff(time)
    backward_areas = np.cumsum((dt * (amplification[:-1] + amplification[1:]) / 2)[::-1])[::-1]
    remaining = np.r_[backward_areas, 0.]
    trapezoid_weights = (np.r_[0., dt] + np.r_[dt, 0.]) / 2
    shift = np.max(remaining)
    outer_weights = trapezoid_weights * np.exp(remaining - shift)
    integrals = np.zeros(resample_weights.shape[0])
    for start in range(0, len(time), chunk):
        sl = slice(start, start + chunk)
        means = resample_weights @ acceleration_squared[sl].T
        integrals += np.sqrt(means) @ outer_weights[sl]
    with np.errstate(divide="ignore"):
        return np.exp(np.log(integrals) + shift)


def _moments(model, config, candidate, split, weights=None):
    num = config["numerics"]
    schedule = Schedule(candidate["theta"], order=config["schedule"]["quadrature"])
    z, reference, eta, component = (
        split["noise"], split["reference"], split["marginal_noise"], split["marginal_component"],
    )
    start = perf_counter()
    lead = leading(model, schedule, z, steps=num["aux_steps"])
    lead_time = perf_counter() - start
    start = perf_counter()
    lipschitz = lip(model, schedule, eta, component, nodes=num["lip_nodes"])
    lip_time = perf_counter() - start
    start = perf_counter()
    bounded = bound(model, schedule, eta, component, steps=num["bound_steps"])
    bound_time = perf_counter() - start
    budgets = config["formal"]["n_steps"]
    max_allowed = num["max_norm_factor"] * np.maximum(
        1., np.maximum(np.linalg.norm(z, axis=1), np.linalg.norm(reference, axis=1))
    )
    fn, failures, large, nfes, euler_seconds = [], [], [], [], []
    for n in budgets:
        start = perf_counter()
        sampled = euler(model, schedule, z, n)
        if sampled.nfe != n:
            raise RuntimeError(f"{candidate['id']} reported {sampled.nfe} velocity calls at NFE {n}")
        euler_seconds.append(perf_counter() - start)
        squared_error = np.sum((sampled.endpoint - reference)**2, axis=1)
        failed = sampled.nonfinite | ~np.isfinite(squared_error)
        squared_error[failed] = np.nan
        fn.append(squared_error)
        failures.append(failed)
        large.append(sampled.max_norm > max_allowed)
        nfes.append(sampled.nfe)
    fn = np.asarray(fn)
    result = {
        "theta": candidate["theta"], "j_per_sample": lead.per_sample, "a2_per_sample": lipschitz.per_sample,
        "b": bounded.value, "lambda": bounded.amplification, "bound_times": bounded.time,
        "fn_per_sample": fn, "nfe": nfes, "failed": failures, "large": large,
        "lead_seconds": lead_time, "lip_seconds": lip_time, "bound_seconds": bound_time,
        "euler_seconds": euler_seconds, "augmented_evaluations": lead.nfe,
    }
    if weights is not None:
        trajectory, marginal = weights
        start = perf_counter()
        result.update({
            "lead_bootstrap": trajectory @ lead.per_sample,
            "lip_bootstrap": marginal @ lipschitz.per_sample,
            "bound_bootstrap": bound_bootstrap(
                bounded.acceleration_squared, bounded.time, bounded.amplification, marginal,
            ),
            "fn_bootstrap": trajectory @ fn.T,
            "bootstrap_seconds": perf_counter() - start,
            "bound_acceleration_squared": bounded.acceleration_squared,
        })
    return result


def _evaluate_bank(model, config, bank, hash_, path, split, weights=None):
    path.mkdir(exist_ok=True, parents=True)
    scores = {method: [] for method in OBJECTIVES}
    fn = []
    record_cost = []
    bootstrap_cost = []
    sample_failures = []
    for i, candidate in enumerate(bank):
        destination = path / f"{candidate['id']}.npz"
        if not destination.exists():
            computed = _moments(model, config, candidate, split, weights)
            _save_npz(destination, bank_sha256=hash_, **computed)
            del computed
        with np.load(destination) as cached:
            if str(cached["bank_sha256"]) != hash_ or not np.array_equal(cached["theta"], candidate["theta"]):
                raise RuntimeError(f"Candidate checkpoint does not match the frozen bank: {destination}")
            scores["LEAD"].append(cached["j_per_sample"].mean())
            scores["LIP"].append(cached["a2_per_sample"].mean())
            scores["BOUND"].append(float(cached["b"]))
            fn.append(cached["fn_per_sample"].mean(axis=1))
            record_cost.append({
                "candidate": candidate["id"], "lead_seconds": float(cached["lead_seconds"]),
                "bound_seconds": float(cached["bound_seconds"]), "lip_seconds": float(cached["lip_seconds"]),
                "all_euler_seconds": float(np.sum(cached["euler_seconds"])),
                "euler_nfe_all_budgets": int(cached["nfe"].sum()),
                "augmented_evaluations": int(cached["augmented_evaluations"]),
                "bootstrap_seconds": float(cached["bootstrap_seconds"]) if weights is not None else None,
            })
            sample_failures.append((cached["failed"].sum(axis=1), cached["large"].sum(axis=1)))
            if weights is not None:
                bootstrap_cost.append({
                    "LEAD": cached["lead_bootstrap"], "LIP": cached["lip_bootstrap"],
                    "BOUND": cached["bound_bootstrap"], "DIRECT_N": cached["fn_bootstrap"],
                })
        if (i + 1) % 10 == 0 or i + 1 == len(bank):
            LOGGER.info("G3 %s checkpoints ready %s/%s", path.name, i + 1, len(bank))
    return (
        {method: np.asarray(values) for method, values in scores.items()}, np.asarray(fn), record_cost,
        bootstrap_cost, np.asarray(sample_failures),
    )


def _choose_validated(scores, fn, budget, candidates):
    selected = {}
    for method in OBJECTIVES:
        finite = np.isfinite(scores[method])
        if not finite.any():
            raise RuntimeError(f"No finite validation candidate for {method}")
        index = int(np.argmin(np.where(finite, scores[method], np.inf)))
        selected[method] = {
            "candidate": candidates[index]["id"], "validation_objective": float(scores[method][index]),
        }
    for i, n in enumerate(budget):
        finite = np.isfinite(fn[:, i])
        if not finite.any():
            raise RuntimeError(f"No finite validation candidate for DIRECT_N:{n}")
        index = int(np.argmin(np.where(finite, fn[:, i], np.inf)))
        selected[f"DIRECT_N:{n}"] = {
            "candidate": candidates[index]["id"], "validation_objective": float(fn[index, i]),
        }
    return selected


def _tolerance(values, multiplier):
    finite = values[np.isfinite(values)]
    return multiplier * max(1., float(np.max(np.abs(finite)))) if finite.size else multiplier


def ranking_summary(score, error, score_boot, error_boot, multiplier, ci):
    """Count ties and reversals, restricting uncertainty-filtered rates to resolved differences."""
    scores_tol, errors_tol = _tolerance(score, multiplier), _tolerance(error, multiplier)
    a, b = np.triu_indices(len(score), 1)
    ds, de = score[a] - score[b], error[a] - error[b]
    failed = ~(np.isfinite(ds) & np.isfinite(de))
    tied = ~failed & ((np.abs(ds) <= scores_tol) | (np.abs(de) <= errors_tol))
    included = ~(failed | tied)
    reversals = (np.sign(ds) != np.sign(de)) & included
    probs = [(1 - ci) / 2, (1 + ci) / 2]
    intervals = np.full((len(a), 4), np.nan)
    pairs = np.flatnonzero(included)
    for start in range(0, len(pairs), PAIR_CHUNK):
        chosen = pairs[start:start + PAIR_CHUNK]
        left, right = a[chosen], b[chosen]
        intervals[chosen, :2] = np.quantile(score_boot[:, left] - score_boot[:, right], probs, axis=0).T
        intervals[chosen, 2:] = np.quantile(error_boot[:, left] - error_boot[:, right], probs, axis=0).T
    slo, shi, elo, ehi = intervals.T
    resolved = included & ((slo > 0) | (shi < 0)) & ((elo > 0) | (ehi < 0))
    resolved_count, raw_count = int(resolved.sum()), int(included.sum())
    unresolved_count = raw_count - resolved_count
    finite = np.isfinite(score) & np.isfinite(error)
    associated = (
        spearmanr(score[finite], error[finite]).statistic
        if finite.sum() >= 2 and np.ptp(score[finite]) > 0 and np.ptp(error[finite]) > 0 else np.nan
    )
    summary = {
        "spearman": _finite(associated),
        "score_tie_atol": scores_tol, "error_tie_atol": errors_tol,
        "total_pairs": len(a), "failed_pairs": int(failed.sum()), "numerical_ties": int(tied.sum()),
        "included_raw_pairs": raw_count, "raw_reversals": int(reversals.sum()),
        "raw_reversal_rate": int(reversals.sum()) / raw_count if raw_count else None,
        "statistically_unresolved_pairs": unresolved_count,
        "unresolved_fraction_non_tied": unresolved_count / raw_count if raw_count else None,
        "included_filtered_pairs": resolved_count, "filtered_reversals": int((reversals & resolved).sum()),
        "filtered_reversal_rate": int((reversals & resolved).sum()) / resolved_count if resolved_count else None,
    }
    return summary, {"left": a, "right": b, "intervals": intervals, "failed": failed,
                     "tied": tied, "inversion": reversals, "resolved": resolved}


def _minimum_floor(config, model, theta, split, budget, minimum):
    """Conservative comparison scale from reference, schedule-grid and floating precision."""
    num = config["numerics"]
    z, ref = split["noise"], split["reference"]
    exact_ref = model.quantile(1., z, xtol=num["reference_refined_xtol"], rtol=num["reference_refined_rtol"])
    order = config["schedule"]["quadrature"]
    coarse = euler(model, Schedule(theta, order=order), z, budget).endpoint
    fine = euler(model, Schedule(theta, order=config["schedule"]["refined_quadrature"]), z, budget).endpoint
    rms = lambda x: float(np.sqrt(np.sum(x**2, axis=1).mean()))
    roundoff = (
        config["g1"]["roundoff_eps_multiplier"] * np.finfo(np.float64).eps * budget
        * max(1., rms(ref), rms(coarse))
    )
    endpoint_floor = rms(exact_ref - ref) + rms(coarse - fine) + roundoff
    mse_floor = 2 * np.sqrt(minimum) * endpoint_floor + endpoint_floor**2
    return float(mse_floor), rms(ref)**2


def _flow_splits(config, output, model, raw):
    with np.load(output / "repeat_0" / "fit_validation.npz") as stored:
        validation = {name: stored[f"validation_{name}"] for name in (
            "noise", "reference", "marginal_noise", "marginal_component",
        )}
    samples = config["formal"]["validation_samples"]
    if (
        any(validation[name].shape != (samples, 2) for name in ("noise", "reference", "marginal_noise"))
        or validation["marginal_component"].shape != (samples,)
    ):
        raise ValueError("G3 requires the full predeclared repeat-0 validation set")
    diagnostic_path = raw / "diagnostic_draws.npz"

    def get_diagnostic():
        start = perf_counter()
        if diagnostic_path.exists():
            with np.load(diagnostic_path) as stored:
                return dict(stored), 0.
        m = config["ranking"]["diagnostic_samples"]
        z = rng(config, "ranking").standard_normal((m, 2))
        marginal_rng = rng(config, "marginal_ranking")
        eta = marginal_rng.standard_normal((m, 2))
        component = np.where(marginal_rng.random(m) < model.p, 1., -1.)
        num = config["numerics"]
        reference = model.quantile(1., z, xtol=num["quantile_xtol"], rtol=num["quantile_rtol"])
        diagnostic = {"noise": z, "reference": reference, "marginal_noise": eta, "marginal_component": component}
        _save_npz(diagnostic_path, **diagnostic)
        return diagnostic, perf_counter() - start

    return validation, get_diagnostic


def _charts(output, rankings, gaps, score_rows, bound_rows, budgets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = output / "figures"
    fig_dir.mkdir(exist_ok=True)

    def save(fig, name):
        for extension in ("pdf", "png"):
            fig.savefig(fig_dir / f"{name}.{extension}", dpi=220)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), layout="constrained")
    for axis, key, label in zip(axes.flat[:3],
            ("raw_reversal_rate", "filtered_reversal_rate", "spearman"),
            ("Raw inversion rate", "Resolved-pair inversion rate", "Spearman correlation")):
        for method in OBJECTIVES:
            rows = [row for row in rankings if row["method"] == method]
            axis.plot(budgets, [row[key] for row in rows], "o-", label=method, color=COLORS[method])
        axis.set_ylabel(label)
        axis.legend()
    ax = axes[1, 1]
    for method in (*OBJECTIVES, "DIRECT_N"):
        rows = [row for row in gaps if row["method"] == method]
        ax.plot(budgets, [row["absolute_gap"] for row in rows], "o-", label=method, color=COLORS[method])
    ax.set_ylabel("Absolute selection gap in F(N)")
    ax.set_yscale("symlog", linthresh=1e-6)
    ax.legend()
    for axis in axes.flat:
        axis.set_xscale("log", base=2)
        axis.set_xticks(budgets, labels=budgets)
        axis.set_xlabel("NFE")
        axis.grid(alpha=0.25)
    save(fig, "g3_ranking_and_selection")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    for axis, n in zip(axes, (8, 32, 128)):
        rows = [row for row in score_rows if row["N"] == n]
        axis.scatter([row["J"] for row in rows], [row["scaled_F_N"] for row in rows], alpha=0.6)
        axis.set(xscale="log", yscale="log", title=f"NFE = {n}", xlabel="J", ylabel=r"$4 N^2 F_N$")
        axis.grid(alpha=0.25)
    save(fig, "g3_lead_scatter")

    fig, axis = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
    valid = [row for row in bound_rows if row["sqrt_J"] is not None and row["B"] is not None]
    xs = [row["sqrt_J"] for row in valid if row["sqrt_J"] > 0 and row["B"] > 0]
    ys = [row["B"] for row in valid if row["sqrt_J"] > 0 and row["B"] > 0]
    axis.scatter(xs, ys, alpha=0.6, color=COLORS["BOUND"])
    if xs:
        lo, hi = min(xs + ys), max(xs + ys)
        axis.plot([lo, hi], [lo, hi], "--", color="0.4", label="Equality")
        axis.legend()
    axis.set(xscale="log", yscale="log", xlabel=r"$\sqrt{J}$", ylabel="B")
    axis.grid(alpha=0.25)
    save(fig, "g3_bound_looseness")


def run_g3(config, output_dir):
    """Freeze validation selections and reuse per-candidate checkpoints on restart."""
    output = Path(output_dir)
    raw = output / "raw" / "g3"
    raw.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    bank_record, bank_hash = _freeze_bank(config, output)
    candidates = bank_record["candidates"]
    model = GMM(p=config["case"]["p"], rho=config["case"]["rho"])
    budgets = config["formal"]["n_steps"]
    validation, get_diagnostic = _flow_splits(config, output, model, raw)
    rank_config = config["ranking"]
    policy = {
        "bank_sha256": bank_hash,
        "validation_inputs_sha256": sha256_file(output / "repeat_0" / "fit_validation.npz"),
        "diagnostic_seed": seed_tuple(config, "ranking"),
        "marginal_diagnostic_seed": seed_tuple(config, "marginal_ranking"),
        "bootstrap_seed": seed_tuple(config, "bootstrap"),
        "bootstrap_children": {"trajectory": 0, "marginal_shared_LIP_BOUND": 1},
        "bootstrap_resamples": rank_config["bootstrap_resamples"], "bootstrap_ci": rank_config["bootstrap_ci"],
        "tie_multiplier": rank_config["tie_multiplier"], "tie_rule": rank_config["tied_pair_rule"],
        "diagnostic_samples": rank_config["diagnostic_samples"],
        "optional_diagnostic_enlargement_used": False, "numerics": config["numerics"],
        "schedule": config["schedule"], "budgets": budgets, "bootstrap_time_chunk": TIME_CHUNK,
    }
    _assert_frozen(output / "g3_protocol.json", policy)
    val_objectives, val_fn, val_cost, _, _ = _evaluate_bank(
        model, config, candidates, bank_hash, raw / "validation", validation,
    )
    chosen = _choose_validated(val_objectives, val_fn, budgets, candidates)
    selection_hash = _assert_frozen(output / "candidate_bank_selected.json", {
        "bank_sha256": bank_hash, "repeat": 0, "methods": chosen,
    })
    diagnostic, reference_seconds = get_diagnostic()
    substreams = np.random.SeedSequence(policy["bootstrap_seed"]).spawn(2)
    m = len(diagnostic["noise"])
    r = policy["bootstrap_resamples"]
    weights = tuple(bootstrap_weights(np.random.default_rng(seed), m, r) for seed in substreams)
    bootstrap_path = raw / "bootstrap_weights.npz"
    if bootstrap_path.exists():
        with np.load(bootstrap_path) as cached:
            if not np.array_equal(cached["trajectory"], weights[0]) or not np.array_equal(cached["marginal"], weights[1]):
                raise RuntimeError("Archived G3 bootstrap weights do not match the configured streams")
    else:
        _save_npz(bootstrap_path, trajectory=weights[0], marginal=weights[1])
    objectives, fn, diag_cost, bootstrap, failure_counts = _evaluate_bank(
        model, config, candidates, bank_hash, raw / "diagnostic", diagnostic, weights,
    )
    by_candidate = {candidate["id"]: i for i, candidate in enumerate(candidates)}
    rankings, gaps, score_rows, bound_rows = [], [], [], []
    pair_archive = {}
    for i, candidate in enumerate(candidates):
        name = candidate["id"]
        j, b, a2 = (objectives[key][i] for key in OBJECTIVES)
        lead_norm = np.sqrt(j)
        bound_rows.append({
            "candidate": name, "J": _finite(j), "sqrt_J": _finite(lead_norm), "B": _finite(b),
            "B_minus_sqrt_J": _finite(b - lead_norm), "B_over_sqrt_J": _finite(b / lead_norm) if lead_norm else None,
        })
        for k, n in enumerate(budgets):
            score_rows.append({
                "candidate": name, "N": n, "J": _finite(j), "B": _finite(b), "A2": _finite(a2),
                "F_N": _finite(fn[i, k]), "scaled_F_N": _finite(4 * n**2 * fn[i, k]),
                "failed_samples": int(failure_counts[i, 0, k]), "large_samples": int(failure_counts[i, 1, k]),
                "validation_J": _finite(val_objectives["LEAD"][i]),
                "validation_B": _finite(val_objectives["BOUND"][i]), "validation_A2": _finite(val_objectives["LIP"][i]),
                "validation_F_N": _finite(val_fn[i, k]),
            })
    boot_fn = np.stack([record["DIRECT_N"] for record in bootstrap], axis=-1)
    boot_objectives = {key: np.stack([record[key] for record in bootstrap], axis=-1) for key in OBJECTIVES}
    reference_moment = float(np.mean(np.sum(diagnostic["reference"]**2, axis=1)))
    for k, n in enumerate(budgets):
        error = fn[:, k]
        valid = np.isfinite(error)
        best = int(np.argmin(np.where(valid, error, np.inf))) if valid.any() else None
        minimum = float(error[best]) if best is not None else None
        floor = limit = None
        if minimum is not None:
            floor, _ = _minimum_floor(config, model, candidates[best]["theta"], diagnostic, n, minimum)
            limit = max(10 * floor, policy["tie_multiplier"] * max(1, reference_moment))
        for method in OBJECTIVES:
            stats, pairs = ranking_summary(
                objectives[method], error, boot_objectives[method], boot_fn[:, k, :],
                rank_config["tie_multiplier"], rank_config["bootstrap_ci"],
            )
            rankings.append({"bank_sha256": bank_hash, "method": method, "N": n, **stats})
            pair_archive.update({f"{method}_{n}_{key}": array for key, array in pairs.items()})
        for method in (*OBJECTIVES, "DIRECT_N"):
            key = f"DIRECT_N:{n}" if method == "DIRECT_N" else method
            selected = chosen[key]["candidate"]
            estimate = _finite(error[by_candidate[selected]])
            gap = estimate - minimum if minimum is not None and estimate is not None else None
            gaps.append({
                "bank_sha256": bank_hash, "method": method, "N": n, "candidate": selected,
                "selected_diagnostic_F_N": estimate,
                "hindsight_candidate": candidates[best]["id"] if best is not None else None,
                "hindsight_minimum_F_N": minimum, "hindsight_minimum_numeric_floor": floor,
                "relative_gap_minimum_required": limit, "absolute_gap": gap,
                "relative_gap": gap / minimum if gap is not None and minimum > limit else None,
            })
    _save_npz(raw / "g3_pair_intervals.npz", **pair_archive)
    write_csv(output / "ranking.csv", rankings)
    write_csv(output / "g3_selection_gap.csv", gaps)
    write_csv(output / "g3_candidate_scores.csv", score_rows)
    write_csv(output / "g3_bound_looseness.csv", bound_rows)
    write_csv(output / "g3_costs.csv", [
        {"split": split, **row} for split, rows in (("validation", val_cost), ("diagnostic", diag_cost)) for row in rows
    ])
    _charts(output, rankings, gaps, score_rows, bound_rows, budgets)
    ratios = [row["B_over_sqrt_J"] for row in bound_rows if row["B_over_sqrt_J"] is not None]
    cost_fields = ("lead_seconds", "bound_seconds", "lip_seconds", "all_euler_seconds", "bootstrap_seconds")
    summary = {
        "status": "completed", "bank_sha256": bank_hash, "selection_sha256": selection_hash,
        "source_count": bank_record["source_count"], "candidate_count": len(candidates),
        "n_diagnostic_samples": m, "n_bootstrap": r,
        "diagnostic_failed_candidate_budgets": int((failure_counts[:, 0, :] > 0).sum()),
        "diagnostic_reference_setup_this_run_seconds": reference_seconds,
        "diagnostic_artifacts_bytes": sum(path.stat().st_size for path in (raw / "diagnostic").glob("*.npz")),
        "B_over_sqrt_J_min": min(ratios) if ratios else None,
        "B_over_sqrt_J_median": float(np.median(ratios)) if ratios else None,
        "B_over_sqrt_J_max": max(ratios) if ratios else None,
        "max_unresolved_fraction_non_tied": max(
            (row["unresolved_fraction_non_tied"] for row in rankings if row["unresolved_fraction_non_tied"] is not None),
            default=None,
        ),
        "candidate_stage_seconds_total": {
            split: {field: sum(row[field] or 0 for row in rows) for field in cost_fields}
            for split, rows in (("validation", val_cost), ("diagnostic", diag_cost))
        },
        "process_peak_rss_mib": _peak_rss_mib(),
        "elapsed_this_run_seconds": perf_counter() - started,
    }
    write_json(output / "g3_status.json", summary)
    return summary
