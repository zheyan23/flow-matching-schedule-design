"""Archive-only, exploratory GMM SECOND_TRUNCATED ranking diagnostic."""

import argparse
from csv import DictReader
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
import platform
import sys
from time import perf_counter
import traceback

import numpy as np

from experiments.g3 import _assert_frozen, _read_json, _save_npz, ranking_summary
from experiments.second_rank import BUDGETS, _selected_indices
from flow_schedule.protocol import sha256_file, write_csv, write_json
from flow_schedule.second import second_per_sample

METHODS = ("LEAD", "SECOND", "SECOND_TRUNCATED", "DIRECT_N")
SCOPES = ("original_mixed_split", "all_validation_scores")


def mse_components(w, q, n):
    """Retain the signed per-sample surrogate, including negative values."""
    leading = np.sum(w**2, axis=-1) / (4*n**2)
    cross = -np.sum(w*q, axis=-1) / n**3
    partial_fourth = np.sum(q**2, axis=-1) / n**4
    return leading, cross, partial_fourth, leading + cross


def _csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(DictReader(stream))


def _files(formal, second):
    paths = {
        "bank": formal / "candidate_bank.json",
        "g3_policy": formal / "g3_protocol.json",
        "g3_validation_draws": formal / "repeat_0/fit_validation.npz",
        "g3_diagnostic_draws": formal / "raw/g3/diagnostic_draws.npz",
        "g3_diagnostic_bootstrap": formal / "raw/g3/bootstrap_weights.npz",
        "second_policy": second / "second_ranking_protocol.json",
        "second_selection": second / "second_frozen_validation_choices.json",
        "second_provenance": second / "second_diagnostic_provenance.json",
        "second_validation_bootstrap": second / "raw/second_validation_bootstrap_weights.npz",
        "second_ranking": second / "second_ranking.csv",
        "second_gaps": second / "second_selection_gap.csv",
        "second_flip_pairs": second / "second_rank_flip_pairs.csv",
    }
    hashes = {key: sha256_file(path) for key, path in paths.items()}
    original = _read_json(paths["g3_policy"])
    policy = _read_json(paths["second_policy"])
    provenance = _read_json(paths["second_provenance"])
    choices = _read_json(paths["second_selection"])
    if (
        hashes["bank"] != original["bank_sha256"]
        or hashes["bank"] != policy["bank_sha256"]
        or hashes["g3_policy"] != policy["source_g3_protocol_sha256"]
        or hashes["g3_validation_draws"] != policy["validation_inputs_sha256"]
        or hashes["g3_diagnostic_draws"] != provenance["diagnostic_draws_sha256"]
        or hashes["g3_diagnostic_bootstrap"] != provenance["archived_weights_sha256"]
        or hashes["second_policy"] != choices["protocol_sha256"]
        or hashes["second_selection"] != provenance["selection_sha256"]
        or list(BUDGETS) != policy["budget"]
        or policy["bootstrap_resamples"] != 500
        or any(policy[key] != original[key] for key in ("bootstrap_resamples", "bootstrap_ci", "tie_multiplier", "tie_rule"))
    ):
        raise ValueError("Frozen G3/SECOND source provenance is inconsistent")
    return paths, hashes, policy, choices


def _summarize_split(formal, second, output, files, hashes, candidates, split):
    g3_raw, second_raw = formal / "raw/g3" / split, second / "raw" / split
    records = [(g3_raw / f"{item['id']}.npz", second_raw / f"{item['id']}.npz") for item in candidates]
    bootstrap_path = files["g3_diagnostic_bootstrap" if split == "diagnostic" else "second_validation_bootstrap"]
    with np.load(bootstrap_path) as stored:
        weights = stored["trajectory" if split == "diagnostic" else "weights"]
    if weights.shape != (500, 2048) or not np.all(weights.sum(axis=1) == 1):
        raise ValueError(f"Wrong original bootstrap weights for {split}")
    cache = output / "raw" / f"{split}_summaries.npz"
    receipt = cache.with_suffix(".json")
    origins = {
        "runner_sha256": sha256_file(__file__), "second_score_source_sha256": sha256_file(Path(__file__).parents[1] / "src/flow_schedule/second.py"),
        "source_sha256": hashes,
        "per_candidate_sha256": {
            item["id"]: {"g3": sha256_file(g3), "second": sha256_file(q)}
            for item, (g3, q) in zip(candidates, records)
        },
    }
    if cache.exists() and receipt.exists():
        stored = _read_json(receipt)
        if stored["origins"] == origins and stored["cache_sha256"] == sha256_file(cache):
            with np.load(cache) as archive:
                return dict(archive), True
    split_hash = hashes[f"g3_{split}_draws"]
    rows = []
    for item, (g3, q_path) in zip(candidates, records):
        with np.load(g3) as prior, np.load(q_path) as augmented:
            if (
                str(prior["bank_sha256"]) != hashes["bank"]
                or not np.array_equal(prior["theta"], item["theta"])
                or str(augmented["split_sha256"]) != split_hash
                or str(augmented["policy_sha256"]) != hashes["second_policy"]
            ):
                raise ValueError(f"Record provenance differs for {split} {item['id']}")
            indices = [list(prior["nfe"]).index(n) for n in BUDGETS]
            j, error = prior["j_per_sample"], prior["fn_per_sample"][indices]
            w, q = augmented["w"], augmented["q"]
            w_refined, q_refined = augmented["w_refined"], augmented["q_refined"]
            if w.shape != (2048, 2) or q.shape != w.shape or j.shape != (2048,) or error.shape != (len(BUDGETS), 2048):
                raise ValueError(f"Record dimensions differ for {split} {item['id']}")
            matched_lead, cross, partial_fourth, truncated = np.moveaxis(
                np.stack([mse_components(w, q, n) for n in BUDGETS]), 1, 0,
            )
            truncated_refined = np.stack([mse_components(w_refined, q_refined, n)[-1] for n in BUDGETS])
            second_score = np.stack([second_per_sample(w, q, n) for n in BUDGETS])
            roundoff = 8*np.finfo(np.float64).eps * (1 + matched_lead + np.abs(cross) + partial_fourth)
            if np.any(np.abs(truncated + partial_fourth - second_score) > roundoff):
                raise ValueError(f"SECOND coefficient identity failed for {split} {item['id']}")
            lead_boot = prior["lead_bootstrap"] if split == "diagnostic" else weights @ j
            error_boot = prior["fn_bootstrap"][:, indices] if split == "diagnostic" else weights @ error.T
        rows.append({
            "LEAD": j.mean(), "SECOND": second_score.mean(axis=1), "SECOND_TRUNCATED": truncated.mean(axis=1),
            "DIRECT_N": error.mean(axis=1), "matched_lead": matched_lead.mean(axis=1),
            "cross": cross.mean(axis=1), "partial_fourth": partial_fourth.mean(axis=1),
            "truncated_refined": truncated_refined.mean(axis=1),
            "LEAD_boot": lead_boot, "SECOND_boot": weights @ second_score.T,
            "SECOND_TRUNCATED_boot": weights @ truncated.T, "DIRECT_N_boot": error_boot,
        })
    arrays = {key: np.stack([row[key] for row in rows], axis=-1) for key in rows[0]}
    if any(not np.isfinite(values).all() for values in arrays.values()):
        raise ValueError(f"Unexpected non-finite values in the completed {split} archive")
    _save_npz(cache, **arrays)
    write_json(receipt, {"origins": origins, "cache_sha256": sha256_file(cache)})
    return arrays, False


def _sign(values, tolerance):
    return 0 if abs(values) <= tolerance else int(np.sign(values))


def _case_audit(diag, n, k, rows, lookup, stats):
    detail = []
    for row in rows:
        left, right = (lookup[row[f"{side}_candidate"]] for side in ("left", "right"))
        score = {
            "g3_lead": float((diag["LEAD"][left] - diag["LEAD"][right]) / (4*n**2)),
            **{key: float(diag[key][k, left] - diag[key][k, right])
               for key in ("matched_lead", "cross", "partial_fourth", "SECOND_TRUNCATED", "SECOND", "DIRECT_N")},
        }
        tolerance = stats["LEAD"]["score_tie_atol"] / (4*n**2)
        matched = _sign(score["matched_lead"], tolerance)
        truncated = _sign(score["SECOND_TRUNCATED"], stats["SECOND_TRUNCATED"]["score_tie_atol"])
        second = _sign(score["SECOND"], stats["SECOND"]["score_tie_atol"])
        truth = _sign(score["DIRECT_N"], stats["SECOND"]["error_tie_atol"])
        detail.append({
            "N": n, "transition": row["transition"], "eligible_in_both_filtered_rates": row["eligible_in_both_filtered_rates"],
            "left_candidate": row["left_candidate"], "right_candidate": row["right_candidate"],
            **{f"{key}_left_minus_right": value for key, value in score.items()},
            "g3_and_matched_lead_agree": _sign(score["g3_lead"], tolerance) == matched,
            "cross_changes_order": bool(matched and truncated and matched != truncated),
            "partial_fourth_changes_order": bool(truncated and second and truncated != second),
            "truncated_agrees_with_actual": bool(truncated and truncated == truth),
            "truncated_numerical_tie": not truncated,
        })
    return detail


def _plots(output, ranking, negatives, gaps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = output / "figures"
    plots.mkdir(exist_ok=True)
    for scope in SCOPES:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        fig.suptitle("Original mixed score splits" if scope == SCOPES[0] else "All scores on validation, target on diagnosis")
        for ax, key, label in zip(axes, ("raw_reversal_rate", "filtered_reversal_rate", "spearman"),
                                  ("Raw inversion rate", "95% resolved-pair inversion rate", "Spearman correlation")):
            for method in METHODS:
                rows = [r for r in ranking if r["ranking_protocol"] == scope and r["method"] == method]
                ax.plot(BUDGETS, [r[key] for r in rows], "o-", label=method)
            ax.set_xscale("log", base=2)
            ax.set_xticks(BUDGETS, BUDGETS)
            ax.set(xlabel="NFE", ylabel=label)
            ax.grid(alpha=.25)
        axes[0].legend(fontsize=8)
        fig.savefig(plots / f"{scope}.pdf")
        fig.savefig(plots / f"{scope}.png", dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for method in METHODS:
        vals = [r for r in gaps if r["method"] == method]
        axes[0].plot(BUDGETS, [100*r["relative_gap"] for r in vals], "o-", label=method)
    for split in ("validation", "diagnostic"):
        vals = [r for r in negatives if r["split"] == split]
        axes[1].plot(BUDGETS, [100*r["negative_fraction"] for r in vals], "o-", label=split)
    axes[0].set_yscale("symlog", linthresh=.01)
    for ax, label in zip(axes, ("Relative selection gap (%)", "Candidates with negative truncated MSE (%)")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUDGETS, BUDGETS)
        ax.set(xlabel="NFE", ylabel=label)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.savefig(plots / "selection_and_negative_scores.pdf")
    fig.savefig(plots / "selection_and_negative_scores.png", dpi=180)
    plt.close(fig)


def run(formal, second, output):
    began = perf_counter()
    paths, hashes, policy, old_choices = _files(formal, second)
    candidates = _read_json(paths["bank"])["candidates"]
    if len(candidates) != 97 or len({row["id"] for row in candidates}) != 97:
        raise ValueError("Expected the original 97 frozen candidates")
    lookup = {row["id"]: k for k, row in enumerate(candidates)}
    (output / "raw").mkdir(exist_ok=True)
    val, reused_val = _summarize_split(formal, second, output, paths, hashes, candidates, "validation")
    chosen = [{
        "N": n, **{method: candidates[_selected_indices(val[method] if method == "LEAD" else val[method][k])]["id"]
                   for method in METHODS},
    } for k, n in enumerate(BUDGETS)]
    for old, new in zip(old_choices["choices"], chosen, strict=True):
        if old["N"] != new["N"] or any(old[m] != new[m] for m in ("LEAD", "SECOND", "DIRECT_N")):
            raise ValueError(f"Archived validation choices differ on N={new['N']}")
    choice_hash = _assert_frozen(output / "frozen_validation_choices.json", {
        "scope": "post-hoc exploratory; validation candidate minima only",
        "candidate_bank_sha256": hashes["bank"], "source_g3_validation_sha256": hashes["g3_validation_draws"],
        "choices": chosen,
    })
    diag, reused_diag = _summarize_split(formal, second, output, paths, hashes, candidates, "diagnostic")
    old_rank = {(r["method"], int(r["N"])): r for r in _csv(paths["second_ranking"])}
    old_gap = {(r["method"], int(r["N"])): r for r in _csv(paths["second_gaps"])}
    old_cases = _csv(paths["second_flip_pairs"])
    ranking, gaps, negatives, scores, cases, case_summary, precision = [], [], [], [], [], [], []
    pair_arrays = {}
    for k, n in enumerate(BUDGETS):
        datum = diag["DIRECT_N"][k]
        truth_boot = diag["DIRECT_N_boot"][:, k]
        stats_by_method = {}
        for scope in SCOPES:
            for method in METHODS:
                split = "validation" if scope == SCOPES[1] or method == "DIRECT_N" else "diagnostic"
                source = val if split == "validation" else diag
                score, boot = source[method], source[f"{method}_boot"]
                if method != "LEAD":
                    score, boot = score[k], boot[:, k]
                stats, pairs = ranking_summary(score, datum, boot, truth_boot, policy["tie_multiplier"], policy["bootstrap_ci"])
                ranking.append({"ranking_protocol": scope, "method": method, "N": n, "score_split": split,
                                "target_split": "diagnostic", **stats})
                pair_arrays.update({f"{scope}_{method}_{n}_{key}": value for key, value in pairs.items()})
                if scope == SCOPES[0]:
                    stats_by_method[method] = stats
                    archived = old_rank.get((method, n))
                    if archived and any(float(archived[key]) != value for key, value in stats.items()):
                        raise ValueError(f"Archived {method} ranking differs on N={n} from original scope")
        existing_cases = [row for row in old_cases if int(row["N"]) == n]
        audited = _case_audit(diag, n, k, existing_cases, lookup, stats_by_method)
        cases.extend(audited)
        for transition in ("repaired", "introduced"):
            selected = [r for r in audited if r["transition"] == transition]
            for subset in ("all_original_flip_pairs", "both_original_ci_resolved"):
                group = selected if subset == "all_original_flip_pairs" else [
                    r for r in selected if r["eligible_in_both_filtered_rates"] == "True"
                ]
                case_summary.append({"N": n, "original_transition": transition, "subset": subset, "pairs": len(group),
                                     **{key: sum(r[key] for r in group) for key in (
                                         "g3_and_matched_lead_agree", "cross_changes_order", "partial_fourth_changes_order",
                                         "truncated_agrees_with_actual", "truncated_numerical_tie")}})
        hindsight = int(_selected_indices(datum))
        minimum = float(datum[hindsight])
        limit = float(old_gap["LEAD", n]["relative_gap_minimum_required"])
        if minimum != float(old_gap["LEAD", n]["hindsight_minimum_F_N"]):
            raise ValueError(f"Archived diagnosis minimum differs on N={n}")
        for method in METHODS:
            winner = chosen[k][method]
            f = float(datum[lookup[winner]])
            gaps.append({"method": method, "N": n, "validation_selected_candidate": winner,
                         "validation_score": float(val[method][lookup[winner]] if method == "LEAD" else val[method][k, lookup[winner]]),
                         "selected_diagnostic_F_N": f, "hindsight_candidate": candidates[hindsight]["id"],
                         "hindsight_minimum_F_N": minimum, "absolute_gap": f-minimum,
                         "relative_gap": (f-minimum)/minimum if minimum > limit else None, "relative_gap_minimum_required": limit})
        for split, source in (("validation", val), ("diagnostic", diag)):
            values = source["SECOND_TRUNCATED"][k]
            refines = source["truncated_refined"][k]
            negative = values[values < 0]
            negatives.append({"split": split, "N": n, "candidates": len(values), "negative_candidates": len(negative),
                              "negative_fraction": len(negative)/len(values), "minimum": float(values.min()),
                              "maximum": float(values.max()), "negative_minimum": float(negative.min()) if len(negative) else None,
                              "negative_maximum": float(negative.max()) if len(negative) else None})
            a, b = np.triu_indices(len(values), 1)
            precision.append({"split": split, "N": n, "max_absolute_score_difference": float(np.max(np.abs(values-refines))),
                              "pair_order_changes": int(np.sum(np.sign(values[a]-values[b]) != np.sign(refines[a]-refines[b]))),
                              "candidate_sign_changes": int(np.sum(np.sign(values) != np.sign(refines))),
                              "primary_minimum": candidates[_selected_indices(values)]["id"],
                              "refined_minimum": candidates[_selected_indices(refines)]["id"]})
            for i, item in enumerate(candidates):
                scores.append({"split": split, "N": n, "candidate": item["id"], "LEAD": float(source["LEAD"][i]),
                               **{key: float(source[key][k, i]) for key in
                                  ("matched_lead", "cross", "partial_fourth", "SECOND", "SECOND_TRUNCATED",
                                   "truncated_refined", "DIRECT_N")}})
    for name, rows in (("ranking", ranking), ("selection_gap", gaps), ("negative_scores", negatives),
                       ("candidate_scores", scores), ("archived_flip_pair_attribution", cases),
                       ("archived_flip_attribution_summary", case_summary), ("archived_grid_sensitivity", precision)):
        write_csv(output / f"{name}.csv", rows)
    _save_npz(output / "raw/pair_intervals.npz", **pair_arrays)
    _plots(output, ranking, negatives, gaps)
    return {
        "classification": "post-hoc exploratory", "input_sha256": hashes,
        "frozen_validation_choices_sha256": choice_hash, "source_sha256": sha256_file(__file__),
        "candidates": len(candidates), "nfe_budgets": list(BUDGETS), "archived_bootstrap_resamples": policy["bootstrap_resamples"],
        "ranking_scopes": list(SCOPES), "archived_baseline_ranking_rows_verified": len(BUDGETS)*3,
        "auxiliary_ode_evaluations": 0, "online_velocity_evaluations": 0,
        "cache_reused": {"validation": reused_val, "diagnostic": reused_diag},
        "platform": platform.platform(), "python": sys.version, "numpy": metadata.version("numpy"),
        "scipy": metadata.version("scipy"), "matplotlib": metadata.version("matplotlib"),
        "elapsed_seconds": perf_counter() - began,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal", type=Path, default=Path("runs/gmm_main/formal"))
    parser.add_argument("--second", type=Path, default=Path("runs/gmm_main/second/ranking"))
    parser.add_argument("--output", type=Path, default=Path("runs/gmm_main/truncated"))
    args = parser.parse_args()
    formal, second, output = (p.resolve() for p in (args.formal, args.second, args.output))
    if any(output.is_relative_to(src) or src.is_relative_to(output) for src in (formal, second.parent)):
        parser.error("Use a separate destination outside the original archives.")
    output.mkdir(parents=True, exist_ok=True)
    log_dir = output / "logs"
    log_dir.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc)
    attempt = log_dir / f"exploratory_{timestamp:%Y%m%dT%H%M%S_%fZ}"
    try:
        status = {"status": "completed", **run(formal, second, output), "started_utc": timestamp.isoformat()}
    except BaseException:
        attempt.with_suffix(".log").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    write_json(attempt.with_suffix(".json"), status)
    write_json(output / "status.json", status)
    message = f"Archive-only exploratory diagnostic completed in {status['elapsed_seconds']:.2f}s: {output}"
    attempt.with_suffix(".log").write_text(message + "\n", encoding="utf-8")
    print(message)


if __name__ == "__main__":
    main()
