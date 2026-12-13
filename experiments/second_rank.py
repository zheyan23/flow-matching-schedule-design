"""Evaluate the second-order criterion on the frozen G3 candidate bank."""

from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
import logging
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.g3 import (
    _assert_frozen, _finite, _read_json, _save_npz, bootstrap_weights, ranking_summary,
)
from experiments.gmm_utils import _peak_rss_mib
from experiments.plot_style import METHOD_COLORS
from flow_schedule.gmm import GMM
from flow_schedule.protocol import sha256_file, write_csv, write_json
from flow_schedule.schedule import Schedule


LOGGER = logging.getLogger(__name__)
BUDGETS = (4, 8, 16, 32, 64)
METHODS = ("LEAD", "SECOND", "DIRECT_N")
COLORS = {**METHOD_COLORS, "SECOND": "tab:purple"}
VALIDATION_BOOTSTRAP_CHILD = 2


def _csv(path, keys):
    with path.open(newline="", encoding="utf-8") as stream:
        return {tuple(row[key] for key in keys): row for row in DictReader(stream)}


def _rms(vectors):
    return float(np.sqrt(np.sum(vectors**2, axis=-1).mean()))


def _augment(model, schedule, z, checkpoint, protocol_hash, split_hash, steps, check_steps):
    from flow_schedule.second import second

    if checkpoint.exists():
        with np.load(checkpoint) as archive:
            if str(archive["policy_sha256"]) != protocol_hash or str(archive["split_sha256"]) != split_hash:
                raise ValueError(f"Second-order checkpoint belongs to another policy or data split: {checkpoint}")
            return dict(archive)
    values = {"policy_sha256": protocol_hash, "split_sha256": split_hash}
    for suffix, step_count in (("", steps), ("_refined", check_steps)):
        start = perf_counter()
        result = second(model, schedule, z, steps=step_count)
        values.update({
            f"endpoint{suffix}": result.endpoint, f"w{suffix}": result.w, f"q{suffix}": result.q,
            f"augmented_seconds{suffix}": perf_counter() - start,
            f"augmented_evaluations{suffix}": result.nfe,
        })
    memory = _peak_rss_mib()
    values["worker_peak_rss_mib"] = np.nan if memory is None else memory
    _save_npz(checkpoint, **values)
    return values


def _augment_candidate(job):
    model, theta, order, z, checkpoint, protocol_hash, split_hash, steps, check_steps = job
    _augment(model, Schedule(theta, order=order), z, checkpoint, protocol_hash, split_hash, steps, check_steps)


def _prepare_augmentations(model, z, raw, candidates, hashes, split, steps, check_steps, order, workers):
    start = perf_counter()
    existing = {item["id"] for item in candidates if (raw / f"{item['id']}.npz").exists()}
    jobs = [
        (model, item["theta"], order, z, raw / f"{item['id']}.npz",
         hashes["policy"], hashes[split], steps, check_steps)
        for item in candidates if item["id"] not in existing
    ]
    if jobs and workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for i, _ in enumerate(pool.map(_augment_candidate, jobs), 1):
                if i % 10 == 0 or i == len(jobs):
                    LOGGER.info("SECOND %s q integration completed %d/%d new candidates", split, i, len(jobs))
    else:
        for job in jobs:
            _augment_candidate(job)
    return existing, perf_counter() - start


def _measure_split(config, formal, output, split, candidates, hashes, z, reference, weights,
                   steps, check_steps, order, workers):
    from flow_schedule.second import second_per_sample

    model = GMM(p=config["case"]["p"], rho=config["case"]["rho"])
    stored = formal / "raw/g3" / split
    raw = output / "raw" / split
    raw.mkdir(parents=True, exist_ok=True)
    existing, generation_wall_seconds = _prepare_augmentations(
        model, z, raw, candidates, hashes, split, steps, check_steps, order, workers,
    )
    costs, precision, components, summaries = [], [], [], []
    cutoff_scale = max(1., _rms(reference)**2)
    for candidate in candidates:
        identifier, theta = candidate["id"], candidate["theta"]
        start = perf_counter()
        with np.load(stored / f"{identifier}.npz") as archive:
            if str(archive["bank_sha256"]) != hashes["bank"] or not np.array_equal(archive["theta"], theta):
                raise ValueError(f"Frozen G3 record does not match {identifier} on {split}")
            all_n = archive["nfe"]
            if not np.array_equal(all_n, config["formal"]["n_steps"]):
                raise ValueError(f"Unexpected G3 Euler budgets for {identifier} on {split}")
            index = [list(all_n).index(n) for n in BUDGETS]
            j = archive["j_per_sample"]
            fn = archive["fn_per_sample"][index]
            baseline_seconds = float(archive["lead_seconds"])
            baseline_stages = int(archive["augmented_evaluations"])
            archived_bootstrap = {key: archive[key] for key in ("lead_bootstrap", "fn_bootstrap")} if split == "diagnostic" else {}
        read_seconds = perf_counter() - start
        checkpoint = raw / f"{identifier}.npz"
        with np.load(checkpoint) as archive:
            if str(archive["policy_sha256"]) != hashes["policy"] or str(archive["split_sha256"]) != hashes[split]:
                raise ValueError(f"Second-order checkpoint belongs to another policy or data split: {checkpoint}")
            result = dict(archive)
        w, q = result["w"], result["q"]
        finest_w, finest_q = result["w_refined"], result["q_refined"]
        if fn.shape != (len(BUDGETS), len(z)) or j.shape != (len(z),):
            raise ValueError(f"Unexpected G3 sample shapes for {identifier} on {split}")
        start = perf_counter()
        fine = np.array([second_per_sample(finest_w, finest_q, n) for n in BUDGETS])
        scores = np.array([second_per_sample(w, q, n) for n in BUDGETS])
        score_seconds = perf_counter() - start
        start = perf_counter()
        results = {
            "lead": float(j.mean()), "fn": fn.mean(axis=1), "second": scores.mean(axis=1),
            "second_refined": fine.mean(axis=1),
        }
        if split == "diagnostic":
            results.update({
                "lead_boot": archived_bootstrap["lead_bootstrap"],
                "fn_boot": archived_bootstrap["fn_bootstrap"][:, index],
                "second_boot": weights @ scores.T,
            })
        else:
            results["fn_boot"] = weights @ fn.T
        bootstrap_seconds = perf_counter() - start
        summaries.append(results)
        delta_w, delta_q = _rms(w - finest_w), _rms(q - finest_q)
        lead_scale, q_scale = _rms(w / 2), _rms(q)
        costs.append({
            "split": split, "candidate": identifier, "samples": len(z), "q_steps": steps,
            "q_check_steps": check_steps, "g3_archive_read_seconds": read_seconds,
            "q_rk4_seconds": float(result["augmented_seconds"]),
            "q_refinement_rk4_seconds": float(result["augmented_seconds_refined"]),
            "q_stage_batched_calls": int(result["augmented_evaluations"]),
            "q_refinement_stage_batched_calls": int(result["augmented_evaluations_refined"]),
            "material_derivative_batched_calls": int(result["augmented_evaluations"]),
            "hessian_action_batched_calls": int(result["augmented_evaluations"]),
            "g3_lead_rk4_seconds_archived": baseline_seconds,
            "g3_lead_stage_calls_archived": baseline_stages, "score_seconds_all_budgets": score_seconds,
            "bootstrap_seconds_all_budgets": bootstrap_seconds, "q_checkpoint_reused": identifier in existing,
            "worker_peak_rss_mib": _finite(result["worker_peak_rss_mib"]),
            "q_checkpoint_bytes": checkpoint.stat().st_size, "added_online_nfe": 0,
        })
        for k, n in enumerate(BUDGETS):
            a, b = results["second"][k], results["second_refined"][k]
            tolerance = config["numerics"]["objective_rtol"] * abs(b) + config["numerics"]["objective_atol_scale"] * cutoff_scale
            precision.append({
                "split": split, "candidate": identifier, "N": n,
                "second": _finite(a), "second_refined": _finite(b),
                "second_absolute_disagreement": _finite(abs(a-b)), "second_tolerance": _finite(tolerance),
                "resolved_under_refinement": bool(np.isfinite(a) and np.isfinite(b) and abs(a-b) <= tolerance),
                "endpoint_rmse": _finite(_rms(result["endpoint"] - reference)),
                "endpoint_refined_rmse": _finite(_rms(result["endpoint_refined"] - reference)),
                "w_rmse_disagreement_over_2N": _finite(delta_w / (2*n)),
                "q_rmse_disagreement_over_N2": _finite(delta_q / n**2),
                "failed_q_samples": int((~np.isfinite(scores[k])).sum()),
            })
            cross = -float(np.sum(w*q, axis=-1).mean()) / n**3
            q_square = q_scale**2 / n**4
            solver_lead = lead_scale**2 / n**2
            components.append({
                "split": split, "candidate": identifier, "N": n,
                "q_over_N2_rmse": _finite(q_scale / n**2),
                "w_over_2N_rmse": _finite(lead_scale / n),
                "q_to_leading_rmse_ratio": _finite(q_scale / (n*lead_scale)) if lead_scale > 0 else None,
                "g3_lead_mse_prediction": _finite(results["lead"] / (4*n*n)),
                "second_solver_lead_mse_prediction": _finite(solver_lead),
                "mse_cross_term": _finite(cross), "q_square_partial_term": _finite(q_square),
                "truncated_mse_through_N_minus3": _finite(solver_lead + cross),
                "second_squared_vector_score": _finite(a), "actual_F_N": _finite(results["fn"][k]),
            })
        if len(summaries) % 10 == 0 or len(summaries) == len(candidates):
            LOGGER.info("SECOND %s candidates archived %d/%d", split, len(summaries), len(candidates))
    combined = {key: np.stack([row[key] for row in summaries], axis=-1) for key in summaries[0]}
    return combined, precision, components, costs, generation_wall_seconds


def _selected_indices(score):
    """Select only from finite validation objectives, using archive order for an exact tie."""
    if not np.all(np.any(np.isfinite(score), axis=-1)):
        raise ValueError("At least one validation objective has no finite candidates")
    return np.argmin(np.where(np.isfinite(score), score, np.inf), axis=-1)


def pair_transitions(lead, second):
    """Count repaired and introduced reversals on shared eligible pairs."""
    included = ~(lead["failed"] | lead["tied"] | second["failed"] | second["tied"])
    resolved = lead["resolved"] & second["resolved"] & included
    change = {
        "repaired": included & lead["inversion"] & ~second["inversion"],
        "introduced": included & ~lead["inversion"] & second["inversion"],
        "persistent_reversal": included & lead["inversion"] & second["inversion"],
        "concordant_both": included & ~lead["inversion"] & ~second["inversion"],
    }
    stats = {"comparable_raw_pairs": int(included.sum()), "comparable_resolved_pairs": int(resolved.sum()),
             "excluded_from_shared_raw_pairs": len(included) - int(included.sum()),
             "unresolved_in_either_among_shared_raw": int((included & ~resolved).sum())}
    for key, mask in change.items():
        stats[f"raw_{key}"] = int(mask.sum())
        stats[f"resolved_{key}"] = int((mask & resolved).sum())
    return stats, change, resolved


def _pair_rows(n, candidates, lead_pairs, second_pairs, component_index, changes, resolved):
    flip_rows, representatives = [], []
    for change in ("repaired", "introduced"):
        rows = []
        for k in np.flatnonzero(changes[change]):
            a = candidates[lead_pairs["left"][k]]["id"]
            b = candidates[lead_pairs["right"][k]]["id"]
            left, right = component_index[a, n], component_index[b, n]
            row = {"N": n, "transition": change, "eligible_in_both_filtered_rates": bool(resolved[k]),
                   "left_candidate": a, "right_candidate": b}
            fields = ("g3_lead_mse_prediction", "mse_cross_term", "q_square_partial_term",
                      "second_squared_vector_score", "actual_F_N", "q_to_leading_rmse_ratio")
            row.update({f"{side}_{field}": item[field] for side, item in (("left", left), ("right", right))
                        for field in fields})
            row.update({f"{field}_left_minus_right": left[field] - right[field] for field in fields[:5]})
            for label, array in (("lead", lead_pairs["intervals"]), ("second", second_pairs["intervals"])):
                # The G3 LEAD interval uses J. Scale to the displayed predicted MSE.
                lo, hi, elo, ehi = array[k]
                scale = 1 / (4*n*n) if label == "lead" else 1.
                row[f"{label}_difference_ci_low"] = _finite(lo * scale)
                row[f"{label}_difference_ci_high"] = _finite(hi * scale)
                row["F_N_difference_ci_low"] = _finite(elo)
                row["F_N_difference_ci_high"] = _finite(ehi)
            rows.append(row)
        if rows:
            representatives.append(max(rows, key=lambda item: abs(item["actual_F_N_left_minus_right"])))
        flip_rows.extend(rows)
    return flip_rows, representatives


def _charts(output, ranking, gaps, transitions, component_summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = output / "figures"
    plots.mkdir(exist_ok=True)

    def save(fig, name):
        for extension in ("pdf", "png"):
            fig.savefig(plots / f"{name}.{extension}", dpi=220)
        plt.close(fig)

    fig, grid = plt.subplots(2, 2, figsize=(10, 7.1), layout="constrained")
    panels = (("raw_reversal_rate", "Raw inversion rate"),
              ("filtered_reversal_rate", "Resolved-pair inversion rate"),
              ("spearman", "Spearman correlation"),
              ("unresolved_fraction_non_tied", "Unresolved fraction among non-ties"))
    for ax, (key, label) in zip(grid.flat, panels):
        for method in METHODS:
            values = [row[key] for row in ranking if row["method"] == method]
            ax.plot(BUDGETS, np.asarray(values, dtype=float), "o-", label=method, color=COLORS[method])
        ax.set(ylabel=label)
        ax.legend()
    for ax in grid.flat:
        ax.set_xscale("log", base=2)
        ax.set(xlabel="Online budget (NFE)")
        ax.set_xticks(BUDGETS, BUDGETS)
        ax.grid(alpha=.25)
    save(fig, "second_rank_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, key in zip(axes, ("absolute_gap", "relative_gap")):
        for method in METHODS:
            values = [row[key] for row in gaps if row["method"] == method]
            ax.plot(BUDGETS, np.asarray(values, dtype=float), "o-", label=method, color=COLORS[method])
        ax.set_xscale("log", base=2)
        ax.set(xlabel="Online budget (NFE)", ylabel=key.replace("_", " ").capitalize())
        ax.set_xticks(BUDGETS, BUDGETS)
        ax.grid(alpha=.25)
        ax.legend()
    save(fig, "second_selection_gap")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, scope, title in zip(axes, ("raw", "resolved"), ("Shared non-tied pairs", "Pairs resolved for both objectives")):
        pos = np.arange(len(BUDGETS))
        for offset, kind, color in ((-.19, "repaired", "tab:green"), (.19, "introduced", "tab:red")):
            ax.bar(pos + offset, [row[f"{scope}_{kind}"] for row in transitions], width=.35, label=kind, color=color)
        ax.set(xticks=pos, xticklabels=BUDGETS, xlabel="Online budget (NFE)", ylabel="Pair count", title=title)
        ax.legend()
    save(fig, "second_rank_transitions")

    fig, ax = plt.subplots(figsize=(6.7, 4.1), layout="constrained")
    rows = [row for row in component_summary if row["split"] == "diagnostic"]
    lo = np.asarray([row["p10_q_to_leading_ratio"] for row in rows], dtype=float)
    mid = np.asarray([row["median_q_to_leading_ratio"] for row in rows], dtype=float)
    hi = np.asarray([row["p90_q_to_leading_ratio"] for row in rows], dtype=float)
    ax.fill_between(BUDGETS, lo, hi, alpha=.2, label="Candidate 10–90%")
    ax.plot(BUDGETS, mid, "o-", label="Candidate median")
    ax.set_xscale("log", base=2)
    ax.set(xlabel="Online budget (NFE)", ylabel=r"$\|q\|_{L^2}/N^2$ relative to $\|w\|_{L^2}/(2N)$")
    ax.set_xticks(BUDGETS, BUDGETS)
    ax.legend()
    ax.grid(alpha=.25)
    save(fig, "second_component_scale")


def run_second_rank(config, formal_dir, output_dir, *, q_steps=1024, check_steps=2048, workers=4):
    """Freeze SECOND on validation only, then compare all three predictors on archived G3 draws."""
    from flow_schedule import second as second_module

    start = perf_counter()
    formal, output = Path(formal_dir).resolve(), Path(output_dir).resolve()
    if output.is_relative_to(formal) or formal.is_relative_to(output):
        raise ValueError("SECOND output and original formal results require separate directories")
    output.mkdir(parents=True, exist_ok=True)
    bank_path = formal / "candidate_bank.json"
    bank = _read_json(bank_path)
    candidates = bank["candidates"]
    prior = _read_json(formal / "g3_protocol.json")
    prior_selections = _read_json(formal / "candidate_bank_selected.json")
    g3_status = _read_json(formal / "g3_status.json")
    rank_config = config["ranking"]
    validation_path = formal / "repeat_0/fit_validation.npz"
    bank_hash = sha256_file(bank_path)
    validation_hash = sha256_file(validation_path)
    if (
        len(candidates) != 97 or bank["source_count"] != 97
        or bank_hash != prior["bank_sha256"] or bank_hash != prior_selections["bank_sha256"]
        or bank_hash != g3_status["bank_sha256"]
        or sha256_file(formal / "candidate_bank_selected.json") != g3_status["selection_sha256"]
        or validation_hash != prior["validation_inputs_sha256"]
        or prior["schedule"] != config["schedule"] or prior["numerics"] != config["numerics"]
        or prior["bootstrap_resamples"] != rank_config["bootstrap_resamples"]
        or prior["tie_multiplier"] != rank_config["tie_multiplier"]
        or prior["tie_rule"] != rank_config["tied_pair_rule"]
        or prior["bootstrap_ci"] != rank_config["bootstrap_ci"]
    ):
        raise ValueError("SECOND requires the frozen G3 candidate bank, validation and numerical protocol")
    q_hashes = {
        "q_module": sha256_file(Path(second_module.__file__)), "second_rank": sha256_file(Path(__file__)),
    }
    policy = {
        "bank_sha256": bank_hash, "source_g3_protocol_sha256": sha256_file(formal / "g3_protocol.json"),
        "source_g3_selection_sha256": sha256_file(formal / "candidate_bank_selected.json"),
        "validation_inputs_sha256": validation_hash, "budget": list(BUDGETS),
        "q_steps": q_steps, "q_check_steps": check_steps, "source_sha256": q_hashes,
        "schedule_quadrature_order": config["schedule"]["quadrature"],
        "bootstrap_resamples": rank_config["bootstrap_resamples"], "bootstrap_ci": rank_config["bootstrap_ci"],
        "tie_multiplier": rank_config["tie_multiplier"], "tie_rule": rank_config["tied_pair_rule"],
        "validation_bootstrap_seed": prior["bootstrap_seed"],
        "validation_bootstrap_child": VALIDATION_BOOTSTRAP_CHILD,
        "diagnostic_bootstrap": "exact archived G3 trajectory weights",
        "representative_case_policy": "greatest absolute diagnostic F_N difference per transition and N; first pair breaks ties",
        "primary_score": "mean squared two-term endpoint prediction; strict order-N^-3 MSE is diagnostic only",
    }
    policy_hash = _assert_frozen(output / "second_ranking_protocol.json", policy)
    hashes = {"bank": bank_hash, "policy": policy_hash, "validation": validation_hash}
    elapsed = perf_counter()
    with np.load(validation_path) as archive:
        val_z, val_ref = archive["validation_noise"], archive["validation_reference"]
    if val_z.shape != (config["formal"]["validation_samples"], 2) or val_ref.shape != val_z.shape:
        raise ValueError("Frozen G3 validation dimensions do not match configuration")
    r = policy["bootstrap_resamples"]
    child = np.random.SeedSequence(policy["validation_bootstrap_seed"],
                                   spawn_key=(VALIDATION_BOOTSTRAP_CHILD,))
    val_weights = bootstrap_weights(np.random.default_rng(child), len(val_z), r)
    (output / "raw").mkdir(exist_ok=True)
    _save_npz(output / "raw/second_validation_bootstrap_weights.npz", weights=val_weights)
    validation_setup_seconds = perf_counter() - elapsed
    order = policy["schedule_quadrature_order"]
    val, vp, vc, vt, val_generation_seconds = _measure_split(
        config, formal, output, "validation", candidates, hashes,
        val_z, val_ref, val_weights, q_steps, check_steps, order, workers,
    )
    second_idx = _selected_indices(val["second"])
    refined_idx = _selected_indices(val["second_refined"])
    g3_selected = prior_selections["methods"]
    candidate_indices = {item["id"]: i for i, item in enumerate(candidates)}
    lead_index = candidate_indices[g3_selected["LEAD"]["candidate"]]
    direct_indices = np.array([candidate_indices[g3_selected[f"DIRECT_N:{n}"]["candidate"]] for n in BUDGETS])
    if lead_index != _selected_indices(val["lead"]) or not np.array_equal(direct_indices, _selected_indices(val["fn"])):
        raise ValueError("Stored G3 validation objectives do not reproduce the archived selections")
    validation_selection_rows = []
    for k, n in enumerate(BUDGETS):
        primary, refined = second_idx[k], refined_idx[k]
        validation_selection_rows.append({
            "N": n, "LEAD": candidates[lead_index]["id"], "DIRECT_N": candidates[direct_indices[k]]["id"],
            "SECOND": candidates[primary]["id"], "SECOND_refined_audit": candidates[refined]["id"],
            "second_validation_score": float(val["second"][k, primary]),
            "second_refined_primary_validation_score": float(val["second_refined"][k, primary]),
            "refined_audit_best_score": float(val["second_refined"][k, refined]),
            "refined_audit_agrees": bool(primary == refined),
        })
    selection_hash = _assert_frozen(output / "second_frozen_validation_choices.json", {
        "protocol_sha256": policy_hash, "choices": validation_selection_rows,
    })
    write_csv(output / "second_validation_selection.csv", validation_selection_rows)
    LOGGER.info("SECOND validation selections frozen before reading G3 diagnostic arrays")

    elapsed = perf_counter()
    diagnostic_path = formal / "raw/g3/diagnostic_draws.npz"
    bootstrap_path = formal / "raw/g3/bootstrap_weights.npz"
    hashes["diagnostic"] = sha256_file(diagnostic_path)
    diagnostic_weights_hash = sha256_file(bootstrap_path)
    _assert_frozen(output / "second_diagnostic_provenance.json", {
        "selection_sha256": selection_hash, "diagnostic_draws_sha256": hashes["diagnostic"],
        "archived_weights_sha256": diagnostic_weights_hash, "diag_seed": prior["diagnostic_seed"],
    })
    with np.load(diagnostic_path) as archive:
        diag_z, diag_ref = archive["noise"], archive["reference"]
    with np.load(bootstrap_path) as archive:
        diag_weights = archive["trajectory"]
    if diag_z.shape != (prior["diagnostic_samples"], 2) or diag_ref.shape != diag_z.shape or diag_weights.shape != (r, len(diag_z)):
        raise ValueError("Frozen G3 diagnostic data or bootstrap dimensions do not match configuration")
    diagnostic_setup_seconds = perf_counter() - elapsed
    diag, dp, dc, dt, diag_generation_seconds = _measure_split(
        config, formal, output, "diagnostic", candidates, hashes,
        diag_z, diag_ref, diag_weights, q_steps, check_steps, order, workers,
    )
    old_rank = _csv(formal / "ranking.csv", ("method", "N"))
    old_gap = _csv(formal / "g3_selection_gap.csv", ("method", "N"))
    ranking, gaps, transitions, flips, representatives, component_summary = [], [], [], [], [], []
    component_index = {(row["candidate"], row["N"]): row for row in dc}
    pair_arrays = {}
    comparison_start = perf_counter()
    for k, n in enumerate(BUDGETS):
        error, error_boot = diag["fn"][k], diag["fn_boot"][:, k]
        methods = {
            "LEAD": (diag["lead"], diag["lead_boot"], lead_index),
            "SECOND": (diag["second"][k], diag["second_boot"][:, k], second_idx[k]),
            "DIRECT_N": (val["fn"][k], val["fn_boot"][:, k], direct_indices[k]),
        }
        pairwise = {}
        frozen_gap = old_gap["LEAD", str(n)]
        hindsight_index = _selected_indices(error)
        hindsight_minimum = float(error[hindsight_index])
        limit = float(frozen_gap["relative_gap_minimum_required"])
        if (float(frozen_gap["hindsight_minimum_F_N"]) != hindsight_minimum
                or frozen_gap["hindsight_candidate"] != candidates[hindsight_index]["id"]):
            raise ValueError(f"Frozen G3 minimum differs on N={n}")
        for method, (score, boot, selected) in methods.items():
            stats, pairs = ranking_summary(score, error, boot, error_boot, policy["tie_multiplier"], policy["bootstrap_ci"])
            if method == "LEAD":
                expected = old_rank[method, str(n)]
                count_keys = ("raw_reversals", "filtered_reversals", "numerical_ties", "statistically_unresolved_pairs")
                if any(stats[key] != int(expected[key]) for key in count_keys):
                    raise ValueError(f"SECOND did not reproduce archived G3 LEAD ranking on N={n}")
            ranking.append({"method": method, "N": n, **stats})
            pair_arrays.update({f"{method}_{n}_{key}": array for key, array in pairs.items()})
            pairwise[method] = pairs
            selected_fn = _finite(error[selected])
            absolute = selected_fn - hindsight_minimum if selected_fn is not None else None
            gaps.append({
                "method": method, "N": n, "validation_selected_candidate": candidates[selected]["id"],
                "selected_diagnostic_F_N": selected_fn, "hindsight_minimum_F_N": hindsight_minimum,
                "hindsight_candidate": candidates[hindsight_index]["id"], "absolute_gap": absolute,
                "relative_gap": absolute / hindsight_minimum if absolute is not None and hindsight_minimum > limit else None,
                "relative_gap_minimum_required": limit,
                "score_data_split": "validation" if method == "DIRECT_N" else "diagnostic",
            })
        lead, changed = pairwise["LEAD"], pairwise["SECOND"]
        counts, states, resolved = pair_transitions(lead, changed)
        transitions.append({"N": n, **counts, "net_raw_reversals_removed": counts["raw_repaired"] - counts["raw_introduced"],
                            "net_joint_resolved_reversals_removed": counts["resolved_repaired"] - counts["resolved_introduced"]})
        rows, examples = _pair_rows(n, candidates, lead, changed, component_index, states, resolved)
        flips.extend(rows)
        representatives.extend(examples)
        for label, rows in (("validation", vc), ("diagnostic", dc)):
            ratios = [x["q_to_leading_rmse_ratio"] for x in rows if x["N"] == n and x["q_to_leading_rmse_ratio"] is not None]
            lo, mid, hi = np.quantile(ratios, [.1, .5, .9]) if ratios else (np.nan,)*3
            component_summary.append({
                "split": label, "N": n, "finite_ratios": len(ratios), "p10_q_to_leading_ratio": _finite(lo),
                "median_q_to_leading_ratio": _finite(mid), "p90_q_to_leading_ratio": _finite(hi),
            })
    comparison_seconds = perf_counter() - comparison_start

    write_csv(output / "second_ranking.csv", ranking)
    write_csv(output / "second_selection_gap.csv", gaps)
    write_csv(output / "second_rank_transitions.csv", transitions)
    write_csv(output / "second_score_precision.csv", vp + dp)
    write_csv(output / "second_candidate_components.csv", vc + dc)
    write_csv(output / "second_component_summary.csv", component_summary)
    write_csv(output / "second_rank_costs.csv", vt + dt)
    for name, rows in (("second_rank_flip_pairs.csv", flips), ("second_rank_representative_cases.csv", representatives)):
        if rows:
            write_csv(output / name, rows)
        else:
            (output / name).write_text("N,transition,left_candidate,right_candidate\n", encoding="utf-8")
    _save_npz(output / "raw/second_pair_intervals.npz", **pair_arrays)
    _charts(output, ranking, gaps, transitions, component_summary)
    result = {
        "status": "completed", "candidate_count": len(candidates), "frozen_bank_sha256": bank_hash,
        "frozen_selection_sha256": selection_hash, "validation_samples": len(val_z), "diagnostic_samples": len(diag_z),
        "bootstrap_resamples": r, "validation_reference_and_bootstrap_setup_seconds": validation_setup_seconds,
        "diagnostic_reference_and_bootstrap_setup_seconds": diagnostic_setup_seconds,
        "ranking_comparison_seconds": comparison_seconds, "q_and_refinement_checkpoint_bytes": sum(row["q_checkpoint_bytes"] for row in vt+dt),
        "q_rk4_archived_seconds": {name: sum(row["q_rk4_seconds"] for row in rows) for name, rows in (("validation", vt), ("diagnostic", dt))},
        "q_refinement_rk4_archived_seconds": {name: sum(row["q_refinement_rk4_seconds"] for row in rows) for name, rows in (("validation", vt), ("diagnostic", dt))},
        "q_worker_count": workers,
        "q_generation_wall_seconds_this_run": {"validation": val_generation_seconds, "diagnostic": diag_generation_seconds},
        "max_single_worker_peak_rss_mib": max((row["worker_peak_rss_mib"] for row in vt + dt if row["worker_peak_rss_mib"] is not None), default=None),
        "precision_unresolved_records": sum(not row["resolved_under_refinement"] for row in vp + dp),
        "refined_selection_differences": sum(not row["refined_audit_agrees"] for row in validation_selection_rows),
        "failed_q_samples_across_score_records": sum(row["failed_q_samples"] for row in vp + dp),
        "process_peak_rss_mib": _peak_rss_mib(), "elapsed_this_run_seconds": perf_counter() - start,
    }
    write_json(output / "second_rank_status.json", result)
    return result
