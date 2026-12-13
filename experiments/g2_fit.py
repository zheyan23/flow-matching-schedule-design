"""Fit the frozen formal GMM schedules using fit and validation data only."""

import csv
from datetime import datetime, timezone
import logging
from pathlib import Path
from time import perf_counter
import traceback
from uuid import uuid4

import numpy as np
from scipy.optimize import minimize

from experiments.artifacts import atomic_json, atomic_npz, read_json
from experiments.gmm_utils import _endpoint_error, _evaluate, _finite, _marginal_draws
from flow_schedule.gmm import GMM
from flow_schedule.objectives import euler
from flow_schedule.protocol import rng, seed_tuple, sha256_file, write_csv
from flow_schedule.schedule import Schedule


LOGGER = logging.getLogger(__name__)
PARAMETERS = ("u1", "u2", "v1", "v2")
FIT_CELLS = ("LEAD", "BOUND", "LIP", "LEAD_TIME")


def _splits(config, model, destination, repeat):
    path = destination / "fit_validation.npz"
    if not path.exists():
        data = {}
        num = config["numerics"]
        for split in ("fit", "validation"):
            count = config["formal"][f"{split}_samples"]
            noise = rng(config, split, repeat).standard_normal((count, 2))
            start = perf_counter()
            data[f"{split}_reference"] = model.quantile(
                1.0, noise, xtol=num["quantile_xtol"], rtol=num["quantile_rtol"],
            )
            data[f"{split}_reference_seconds"] = perf_counter() - start
            start = perf_counter()
            data[f"{split}_reference_refined"] = model.quantile(
                1.0, noise, xtol=num["reference_refined_xtol"], rtol=num["reference_refined_rtol"],
            )
            data[f"{split}_reference_refined_seconds"] = perf_counter() - start
            data[f"{split}_noise"] = noise
            marginal = _marginal_draws(model, rng(config, f"marginal_{split}", repeat), count)
            data[f"{split}_marginal_noise"], data[f"{split}_marginal_component"] = marginal
        atomic_npz(path, compressed=True, **data)
        references = {key: float(value) for key, value in data.items() if key.endswith("_seconds")}
        atomic_json(destination / "split_provenance.json", {
            "sha256": sha256_file(path), "reference_seconds": references,
            "streams": {key: seed_tuple(config, key, repeat)
                        for key in ("fit", "validation", "marginal_fit", "marginal_validation", "starts")},
        })
    with np.load(path) as arrays:
        return dict(arrays)


def _params(point, method):
    coords = point.tolist()
    return coords + coords if method == "LEAD_TIME" else coords


def _value(config, model, method, budget, theta, data, split, refined=False):
    order = config["schedule"]["refined_quadrature" if refined else "quadrature"]
    objective = "LEAD" if method == "LEAD_TIME" else method
    reference = f"{split}_reference" + ("_refined" if refined else "")
    return _evaluate(
        objective, model, Schedule(theta, order=order),
        data[f"{split}_noise"], data[reference],
        (data[f"{split}_marginal_noise"], data[f"{split}_marginal_component"]),
        budget, config["numerics"], fine=refined,
    )


def _restart(config, model, method, budget, data, start, restart, directory):
    receipt_path = directory / f"restart_{restart}.json"
    if receipt_path.exists():
        return read_json(receipt_path)

    attempt = f"restart_{restart}_{uuid4().hex}"
    trace_path = directory / f"{attempt}_trace.csv"
    formal = config["formal"]
    start = np.asarray(start[:2] if method == "LEAD_TIME" else start, dtype=np.float64)
    columns = ("call", *PARAMETERS, "objective", "objective_status", "objective_seconds",
               "batched_drift_or_augmented_rhs_calls", "derivative_time_evaluations")
    calls = nonfinite = 0
    best = None
    total_rhs = total_derivative = 0

    with trace_path.open("w", encoding="utf-8", newline="", buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        stream.flush()

        def objective(point):
            nonlocal calls, nonfinite, best, total_rhs, total_derivative
            theta = _params(point, method)
            tick = perf_counter()
            value, rhs, derivative = _value(config, model, method, budget, theta, data, "fit")
            seconds = perf_counter() - tick
            calls += 1
            total_rhs += rhs
            total_derivative += derivative
            value = _finite(value)
            if value is None:
                nonfinite += 1
            elif best is None or value < best["fit_objective"]:
                best = {"theta": theta, "fit_objective": value, "selected_call": calls}
            writer.writerow({
                "call": calls, **dict(zip(PARAMETERS, theta)), "objective": value,
                "objective_status": "finite" if value is not None else "nonfinite",
                "objective_seconds": seconds,
                "batched_drift_or_augmented_rhs_calls": rhs,
                "derivative_time_evaluations": derivative,
            })
            stream.flush()
            return np.inf if value is None else value

        LOGGER.info("%s %s restart %s started", method, budget, restart)
        tick = perf_counter()
        try:
            result = minimize(
                objective, start, method="Powell",
                bounds=[tuple(config["schedule"]["bounds"])] * len(start),
                options={
                    "maxfev": formal["maxfev"], "xtol": formal.get("xtol", 1e-3),
                    "ftol": formal.get("ftol", 1e-5),
                },
            )
            fit_seconds = perf_counter() - tick
            if calls != result.nfev or calls > formal["maxfev"]:
                raise RuntimeError("Powell objective call accounting mismatch")
        except Exception:
            atomic_json(directory / f"{attempt}_failure.json", {
                "method": method, "n_steps": budget, "restart": restart, "trace": trace_path.name,
                "calls": calls, "elapsed_seconds": perf_counter() - tick,
                "traceback": traceback.format_exc(),
            })
            raise

    row = {
        "method": method, "n_steps": budget, "restart": restart,
        "start_theta": _params(start, method), "trace": trace_path.name,
        "calls": calls, "call_cap": formal["maxfev"], "nonfinite_calls": nonfinite,
        "optimizer_success": bool(result.success), "optimizer_status": int(result.status),
        "optimizer_message": str(result.message), "optimizer_theta": _params(result.x, method),
        "optimizer_objective": _finite(result.fun), "fit_seconds": fit_seconds,
        "batched_drift_or_augmented_rhs_calls": total_rhs,
        "derivative_time_evaluations": total_derivative,
        "theta": None, "fit_objective": None, "selected_call": None,
        "validation_objective": None, "validation_objective_refined": None,
        "validation_seconds": 0.0,
    }
    if best is not None:
        row.update(best)
        tick = perf_counter()
        for refined, name in ((False, "validation_objective"), (True, "validation_objective_refined")):
            value, _, _ = _value(config, model, method, budget, best["theta"], data, "validation", refined)
            row[name] = _finite(value)
        row["validation_seconds"] = perf_counter() - tick
    atomic_json(receipt_path, row)
    LOGGER.info("%s %s restart %s complete, calls=%s fit_seconds=%.3f optimizer_status=%s val=%s",
                method, budget, restart, calls, fit_seconds, row["optimizer_message"], row["validation_objective"])
    return row


def _feasible(config, method, theta):
    dense = Schedule(theta, order=config["schedule"]["refined_quadrature"]).evaluate(np.linspace(0.0, 1.0, 1025))
    a, b = config["schedule"]["bounds"]
    low = min(theta) - a
    high = b - max(theta)
    finite = bool(all(np.isfinite(getattr(dense, field)).all() for field in dense.__dataclass_fields__))
    eps = 2e-13
    endpoints = max(abs(dense.s[0]), abs(dense.s[-1] - 1.0), abs(dense.c[0] - 1.0), abs(dense.c[-1] - 1.0))
    result = {
        "min_c": float(dense.c.min()), "min_s_prime": float(dense.ds.min()),
        "min_beta_prime": float(dense.dbeta.min()), "max_alpha_prime": float(dense.dalpha.max()),
        "endpoint_max_abs_error": float(endpoints), "box_margin": min(low, high),
        "time_only_max_abs_c_minus_one": float(np.max(np.abs(dense.c - 1.0))) if method == "LEAD_TIME" else None,
    }
    result["passed"] = bool(
        finite and endpoints <= eps and low >= 0 and high >= 0 and result["min_c"] > 0
        and result["min_s_prime"] > 0 and result["min_beta_prime"] > 0 and result["max_alpha_prime"] < 0
        and (method != "LEAD_TIME" or (theta[:2] == theta[2:] and result["time_only_max_abs_c_minus_one"] <= eps))
    )
    return result


def _resolution(num, moment, coarse, fine):
    if coarse is None or fine is None:
        return {"coarse": coarse, "refined": fine, "absolute_change": None, "threshold": None, "passed": False}
    difference = abs(coarse - fine)
    threshold = num["objective_atol_scale"] * max(1, moment) + num["objective_rtol"] * abs(fine)
    return {"coarse": coarse, "refined": fine, "absolute_change": difference,
            "threshold": threshold, "passed": difference <= threshold}


def _select(config, model, method, budget, data, rows):
    """Validate restart choice first, then retain its independent resolution audits."""
    num = config["numerics"]
    rankable = [row for row in rows if row["validation_objective"] is not None]
    fit_seconds = sum(row["fit_seconds"] for row in rows)
    val_seconds = sum(row["validation_seconds"] for row in rows)
    common = {
        "method": method, "n_steps": budget, "offline_fit_seconds": fit_seconds,
        "offline_validation_seconds": val_seconds,
        "offline_numerical_check_seconds": 0.0,
        "offline_reference_seconds": sum(
            float(data[f"{split}_reference_seconds"]) for split in ("fit", "validation")
        ) if method == "DIRECT_N" else 0.0,
        "calls": sum(row["calls"] for row in rows),
        "nonfinite_calls": sum(row["nonfinite_calls"] for row in rows),
        "optimizer_successes": sum(row["optimizer_success"] for row in rows),
    }
    if not rankable:
        return {**common, "selection_status": "fit_failed", "theta": None, "restart": None,
                "validation_objective": None, "objective_resolution_passed": False}

    selected = min(rankable, key=lambda row: (row["validation_objective"], row["restart"]))
    refined_rankable = [row for row in rankable if row["validation_objective_refined"] is not None]
    refined_choice = None
    if refined_rankable:
        refined_choice = min(refined_rankable, key=lambda row: (row["validation_objective_refined"], row["restart"]))
    tick = perf_counter()
    moments = {split: float(np.mean(np.sum(data[f"{split}_reference"] ** 2, axis=-1)))
               for split in ("fit", "validation")}
    fit_refined = _finite(_value(config, model, method, budget, selected["theta"], data, "fit", True)[0])
    checked = {
        "fit": _resolution(num, moments["fit"], selected["fit_objective"], fit_refined),
        "validation": _resolution(num, moments["validation"], selected["validation_objective"],
                                  selected["validation_objective_refined"]),
    }
    gains = {}
    for split in ("fit", "validation"):
        identity = [_finite(_value(config, model, method, budget, [0.0] * 4, data, split, level)[0])
                    for level in (False, True)]
        values = [checked[split]["coarse"], checked[split]["refined"]]
        gain = [base - selected_value if base is not None and selected_value is not None else None
                for base, selected_value in zip(identity, values)]
        gains[split] = {
            "identity_coarse": identity[0], "identity_refined": identity[1],
            "coarse_gain_vs_identity": gain[0], "refined_gain_vs_identity": gain[1],
            "gain_disappeared": gain[0] is not None and gain[1] is not None and gain[0] > 0 >= gain[1],
        }
    feasible = _feasible(config, method, selected["theta"])
    resolved = all(item["passed"] for item in checked.values()) and not any(
        result["gain_disappeared"] for result in gains.values()
    )
    status = "selected" if resolved and feasible["passed"] else (
        "unresolved_objective_precision" if feasible["passed"] else "infeasible_schedule"
    )
    return {
        **common,
        "theta": selected["theta"], "restart": selected["restart"],
        "selection_status": status,
        "fit_objective": selected["fit_objective"], "validation_objective": selected["validation_objective"],
        "objective_resolution_passed": resolved, "objective_resolution": checked,
        "gain_audit": gains, "feasibility": feasible,
        "offline_numerical_check_seconds": perf_counter() - tick,
        "selected_restart_optimizer_success": selected["optimizer_success"],
        "selected_restart_optimizer_message": selected["optimizer_message"],
        "refined_validation_best_restart": None if refined_choice is None else refined_choice["restart"],
        "restart_choice_agrees_under_refinement": (
            refined_choice is not None and refined_choice["restart"] == selected["restart"]
        ),
    }


def _validation_endpoint(config, model, theta, data, budget, refined):
    order = config["schedule"]["refined_quadrature" if refined else "quadrature"]
    simulation = euler(model, Schedule(theta, order=order), data["validation_noise"], budget)
    reference = data["validation_reference" + ("_refined" if refined else "")]
    _, losses, failed = _endpoint_error(simulation, reference)
    if simulation.nfe != budget:
        raise RuntimeError("Euler NFE accounting mismatch in validation")
    return None if np.any(failed) else _finite(np.mean(losses))


def _offline_seconds(record):
    return sum(record.get(key, 0.0) for key in (
        "offline_fit_seconds", "offline_validation_seconds", "offline_reference_seconds",
        "offline_numerical_check_seconds",
    ))


def _practical_selection(config, model, data, schedules, repeat):
    """Freeze finite-budget validation selections before test data are opened."""
    rows = []
    for budget in config["formal"]["n_steps"]:
        lead, direct = schedules["LEAD"], schedules[f"DIRECT_N:{budget}"]
        records = (lead, direct)
        scores = [None if record["theta"] is None else _validation_endpoint(
            config, model, record["theta"], data, budget, False
        ) for record in records]
        finer = [None if record["theta"] is None else _validation_endpoint(
            config, model, record["theta"], data, budget, True
        ) for record in records]
        costs = [_offline_seconds(record) for record in records]
        row = {
            "repeat": repeat, "n_steps": budget, "lead_validation_f_n": scores[0],
            "direct_validation_f_n": scores[1], "lead_validation_f_n_refined": finer[0],
            "direct_validation_f_n_refined": finer[1], "tie_tolerance": None,
            "lead_offline_seconds": costs[0], "direct_offline_seconds": costs[1],
            "selection_status": "missing_or_unresolved_fit", "selected_method": None,
            **{name: None for name in PARAMETERS},
        }
        if any(value is None for value in scores + finer) or any(
            record["selection_status"] != "selected" for record in records
        ):
            rows.append(row)
            continue
        tie = max(
            1e-12 * max(1.0, *scores),
            sum(abs(a - b) for a, b in zip(scores, finer)),
        )
        tied = abs(scores[0] - scores[1]) <= tie
        winner = int((costs[1] < costs[0]) if tied else (scores[1] < scores[0]))
        row.update({
            "tie_tolerance": tie, "selection_status": "cost_tiebreak" if tied else "lower_validation_f_n",
            "selected_method": records[winner]["method"],
            **dict(zip(PARAMETERS, records[winner]["theta"])),
        })
        rows.append(row)
    return rows


def run_g2_fit(config, output_dir, repeat):
    """Complete or resume all formal calibration cells for one independent repeat."""
    formal = config["formal"]
    if not 0 <= repeat < formal["repeats"]:
        raise ValueError(f"Repeat {repeat} is outside the frozen calibration repeats")
    destination = Path(output_dir) / f"repeat_{repeat}"
    destination.mkdir(parents=True, exist_ok=True)
    frozen_path = destination / "selected_schedules.json"
    if frozen_path.exists():
        LOGGER.info("G2 repeat %d selections already frozen", repeat)
        return read_json(frozen_path)

    model = GMM(p=config["case"]["p"], rho=config["case"]["rho"])
    data = _splits(config, model, destination, repeat)
    starts = np.vstack((
        np.zeros(4), rng(config, "starts", repeat).uniform(-0.5, 0.5, size=(formal["starts"] - 1, 4)),
    ))
    atomic_json(destination / "starts.json", {"joint": starts.tolist(), "time_only": starts[:, :2].tolist()})
    all_restarts = []
    schedules = {
        "ORIGINAL": {"method": "ORIGINAL", "n_steps": None, "theta": [0.0] * 4, "restart": None,
                     "selected_restart_optimizer_success": None, "selection_status": "selected",
                     "validation_objective": None, "calls": 0, "objective_resolution_passed": True,
                     "offline_fit_seconds": 0.0, "feasibility": _feasible(config, "ORIGINAL", [0.0] * 4)},
    }
    cells = [(method, None) for method in FIT_CELLS] + [("DIRECT_N", n) for n in formal["n_steps"]]
    for method, budget in cells:
        key = method if budget is None else f"{method}:{budget}"
        directory = destination / "optimization" / key.replace(":", "_")
        directory.mkdir(parents=True, exist_ok=True)
        attempts = [_restart(config, model, method, budget, data, start, i, directory)
                    for i, start in enumerate(starts)]
        all_restarts.extend({**row, "cell": key,
                             "trace": (directory.relative_to(destination) / row["trace"]).as_posix()}
                            for row in attempts)
        checkpoint = directory / "selection.json"
        if checkpoint.exists():
            selected = read_json(checkpoint)
        else:
            selected = _select(config, model, method, budget, data, attempts)
            atomic_json(checkpoint, selected)
        schedules[key] = selected
        LOGGER.info("G2 repeat %d cell %s frozen: %s", repeat, key, selected["selection_status"])

    transfer = schedules.get("DIRECT_N:16")
    if transfer is not None:
        schedules["DIRECT16_TRANSFER"] = {**transfer, "method": "DIRECT16_TRANSFER", "reuses": "DIRECT_N:16"}
    practical = _practical_selection(config, model, data, schedules, repeat)
    write_csv(destination / "validation_selection.csv", practical)
    write_csv(destination / "fit_restarts.csv", all_restarts)
    write_csv(destination / "schedules.csv", [
        {"cell": name, "method": record["method"], "n_steps": record["n_steps"],
         **dict(zip(PARAMETERS, record["theta"] or [None] * 4)),
         "restart": record["restart"], "selection_status": record["selection_status"],
         "validation_objective": record["validation_objective"],
         "objective_resolution_passed": record["objective_resolution_passed"],
         "offline_fit_seconds": record["offline_fit_seconds"], "calls": record["calls"],
         **record.get("feasibility", {})}
        for name, record in schedules.items()
    ])
    manifest = {
        "case": config["case"]["id"], "repeat": repeat, "schedules": schedules,
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "fit_validation_sha256": sha256_file(destination / "fit_validation.npz"),
        "practical_selection_sha256": sha256_file(destination / "validation_selection.csv"),
        "fit_seconds_total": sum(schedules[method if budget is None else f"{method}:{budget}"]["offline_fit_seconds"]
                                 for method, budget in cells),
        "elapsed_fit_calls_total": sum(row["calls"] for row in all_restarts),
        "optimizer_successes": sum(row["optimizer_success"] for row in all_restarts),
        "optimizer_starts": len(all_restarts),
    }
    atomic_json(frozen_path, manifest)
    return manifest

