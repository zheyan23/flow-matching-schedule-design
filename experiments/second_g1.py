"""Validate the SECOND endpoint expansion on the archived G1 schedules and draws."""

from contextlib import ExitStack
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.g1 import rmse
from experiments.plot_style import METHOD_COLORS
from flow_schedule.gmm import GMM
from flow_schedule.objectives import euler
from flow_schedule.protocol import sha256_file, write_csv, write_json
from flow_schedule.schedule import Schedule
from flow_schedule.second import second

SCHEDULES = {"pre-fit": ("identity", "sobol_000"), "post-fit": ("LEAD", "BOUND", "LIP")}
SERIES = {"endpoint": 1, "leading_residual": 2, "second_residual": 3}
COLORS = {**METHOD_COLORS, "identity": METHOD_COLORS["ORIGINAL"], "sobol_000": "tab:purple"}


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _rate(previous, current, steps):
    if previous is None or current is None or min(previous, current) <= 0:
        return None
    return float(np.log(previous / current) / np.log(steps))


def _order_windows(rows, tolerance, consecutive):
    """Keep all consecutive intervals in order and reset the window at an unresolved edge."""
    windows = {}
    for name, order in SERIES.items():
        first = None
        streak = longest = 0
        for i, row in enumerate(rows):
            rate = row[f"{name}_order_from_previous"]
            supported = row[f"{name}_interval_resolved"] and abs(rate - order) <= tolerance
            streak = streak + 1 if supported else 0
            longest = max(longest, streak)
            if streak >= consecutive and first is None:
                first = rows[i - streak]["N"]
        windows[name] = {"longest_consecutive_resolved_near_order": longest, "first_supported_left_N": first}
    return windows


def _metrics(error, w, q, n, endpoint_floor, w_delta, q_delta, fraction):
    lead, correction = -w / (2 * n), q / n**2
    remaining = error - lead
    doubly_corrected = remaining - correction
    measured = (rmse(error), rmse(remaining), rmse(doubly_corrected))
    leading_floor = endpoint_floor + w_delta / (2 * n)
    floors = (endpoint_floor, leading_floor, leading_floor + q_delta / n**2)
    row = {}
    for name, measured_rmse, floor in zip(SERIES, measured, floors):
        row[f"{name}_rmse"] = _finite(measured_rmse)
        row[f"{name}_floor"] = _finite(floor)
        row[f"{name}_resolved"] = bool(np.isfinite(measured_rmse) and np.isfinite(floor)
                                       and measured_rmse > 0 and floor <= fraction * measured_rmse)
    lead_rms, correction_rms = rmse(lead), rmse(correction)
    # The squared vector prediction adds a partial fourth-order term to the
    # asymptotic MSE truncated after its N^-3 cross term.
    strict_mse = np.mean(np.sum(lead**2 + 2 * lead * correction, axis=1))
    row.update(
        lead_prediction_rmse=_finite(lead_rms),
        q_term_rmse=_finite(correction_rms),
        q_over_lead_rms=_finite(correction_rms / lead_rms) if lead_rms > 0 else None,
        w_aux_contribution_to_floor=_finite(w_delta / (2 * n)),
        q_aux_contribution_to_floor=_finite(q_delta / n**2),
        observed_mse=_finite(measured[0]**2),
        strict_third_order_mse=_finite(strict_mse),
        squared_vector_prediction_mse=_finite(rmse(lead + correction)**2),
        partial_fourth_order_q_squared_mse=_finite(correction_rms**2),
    )
    return row, remaining, doubly_corrected


def _figure(output, rows):
    schedule_names = tuple(name for names in SCHEDULES.values() for name in names)
    budgets = [row["N"] for row in rows if row["schedule"] == schedule_names[0]]
    titles = ("Euler endpoint error", "Leading term removed", "Leading and next-order terms removed")
    for rates in (False, True):
        fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.7), layout="constrained")
        for ax, (series, order), title in zip(axes, SERIES.items(), titles):
            suffix, flag = ("order_from_previous", "interval_resolved") if rates else ("rmse", "resolved")
            for label in schedule_names:
                values = [row for row in rows if row["schedule"] == label]
                y = np.array([row[f"{series}_{suffix}"] for row in values], dtype=np.float64)
                valid = np.isfinite(y)
                resolved = np.array([row[f"{series}_{flag}"] for row in values])
                color = COLORS[label]
                ax.plot(np.asarray(budgets)[valid], y[valid], "o-", color=color, label=label, markersize=4)
                unresolved = valid & ~resolved
                if unresolved.any():
                    ax.scatter(np.asarray(budgets)[unresolved], y[unresolved], s=35, marker="s",
                               facecolors="white", edgecolors=color, zorder=4)
                if not rates and series == "second_residual":
                    ax.plot(budgets, [row[f"{series}_floor"] for row in values], ":", color=color, alpha=0.55)
            if rates:
                ax.axhline(order, linestyle="--", color="0.4", alpha=0.75)
                ax.set_ylabel("Local observed order")
            else:
                template = [row[f"{series}_rmse"] for row in rows if row["schedule"] == schedule_names[0]]
                anchor = np.asarray(budgets) / budgets[0]
                guide = template[0] * anchor**(-order)
                ax.plot(budgets, guide, "--", color="0.4", alpha=0.75)
                ax.set(yscale="log", ylabel="Vector RMSE")
            ax.set(xscale="log", xlabel="Finer N in interval" if rates else "Euler updates (NFE)", title=title)
            ax.set_xticks(budgets, [str(n) for n in budgets], fontsize=8)
            ax.grid(alpha=0.22)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False)
        subtitle = "Local orders · open squares mark unresolved estimates" if rates else (
            "Residual convergence · dotted lines show SECOND numerical floors"
        )
        fig.suptitle(f"GMM-MAIN SECOND | {subtitle}")
        name = "second_g1_orders" if rates else "second_g1_residuals"
        for ext in ("pdf", "png"):
            fig.savefig(output / f"{name}.{ext}", dpi=220)
        plt.close(fig)


def run_second_g1(config, formal_root, output_dir, prefit_dir):
    """Read previous G1 inputs and keep a matched refinement audit for each residual."""
    started = perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "raw").mkdir(exist_ok=True)
    paths = {"pre-fit": Path(prefit_dir), "post-fit": Path(formal_root) / "postfit_g1"}
    settings, num = config["g1"], config["numerics"]
    n_grid = settings["steps"]
    fraction = settings["max_floor_fraction"]
    tolerance, consecutive = settings["residual_order_tolerance"], settings["consecutive_resolved_intervals"]
    coarse_order = config["schedule"]["quadrature"]
    fine_order = config["schedule"]["refined_quadrature"]
    levels = (num["aux_steps"], num["aux_refined_steps"], 2 * num["aux_refined_steps"])
    policy = {
        "schedules": SCHEDULES, "N": n_grid, "auxiliary_meshes": list(levels),
        "schedule_quadrature_orders": [coarse_order, fine_order],
        "primary_auxiliary_mesh": levels[-1], "primary_auxiliary_schedule_order": fine_order,
        "floor_fraction": fraction, "near_order_tolerance": tolerance,
        "required_consecutive_intervals": consecutive,
        "third_order_evidence_required_in": list(paths),
        "inputs_sha256": {
            phase: {name: sha256_file(path / name) for name in ("g1_status.json", "g1_convergence.csv", "raw/g1_arrays.npz")}
            for phase, path in paths.items()
        },
    }
    write_json(output / "second_g1_policy.json", policy)
    model = GMM(p=config["case"]["p"], rho=config["case"]["rho"])
    residual_rows, auxiliary_rows, costs = [], [], []
    schedules = {}
    with ExitStack() as stack:
        previous = {}
        original_rows = {}
        for phase, path in paths.items():
            status = json.loads((path / "g1_status.json").read_text(encoding="utf-8"))
            if not status["passed"]:
                raise ValueError(f"Need passed archived G1 status at {path}")
            previous[phase] = stack.enter_context(np.load(path / "raw" / "g1_arrays.npz"))
            with (path / "g1_convergence.csv").open(newline="", encoding="utf-8") as stream:
                original_rows[phase] = {(r["schedule"], int(r["N"])): r for r in csv.DictReader(stream)}
        prefit = previous["pre-fit"]
        keys = ("z", "reference", "reference_coarse", "reference_dop853")
        raw = {key: prefit[key] for key in keys}
        for key in keys:
            if not np.array_equal(raw[key], previous["post-fit"][key]):
                raise ValueError(f"Archives have mismatched repeated input {key}.")
        z, ref, ref_coarse, ref_dop853 = (raw[key] for key in keys)
        delta_coarse = rmse(ref - ref_coarse)
        delta_dop853 = rmse(ref - ref_dop853)
        reference_floor = max(delta_coarse, delta_dop853)
        reference_scale = max(1.0, rmse(ref))
        ref_check = {
            "quantile_refinement_rmse": delta_coarse,
            "independent_dop853_difference_rmse": delta_dop853,
            "independent_dop853_max_coordinate_difference": float(np.max(np.abs(ref - ref_dop853))),
            "reference_floor_rmse": reference_floor,
        }

        for phase, names in SCHEDULES.items():
            archived = previous[phase]
            for name in names:
                theta = archived[f"{name}_theta"]
                raw[f"{name}_theta"] = theta
                schedule = Schedule(theta, order=coarse_order)
                schedule_fine = Schedule(theta, order=fine_order)
                experiments = [(step, coarse_order, schedule) for step in levels]
                experiments.append((levels[-1], fine_order, schedule_fine))
                outputs = []
                for steps, order, current_schedule in experiments:
                    tick = perf_counter()
                    result = second(model, current_schedule, z, steps=steps)
                    costs.append({"schedule": name, "phase": phase, "operation": "augmented_X_w_q_RK4",
                                  "auxiliary_steps": steps, "schedule_order": order, "rhs_evaluations": result.nfe,
                                  "extra_derivative_stages": result.nfe, "seconds": perf_counter() - tick})
                    match = result.nfe == 4 * steps
                    if not match:
                        raise ValueError("Unexpected SECOND augmented RHS count.")
                    outputs.append(result)
                    suffix = f"rk{steps}_quad{order}"
                    for key in ("endpoint", "w", "q"):
                        raw[f"{name}_{key}_{suffix}"] = getattr(result, key)
                w_archived = archived[f"{name}_w"]
                archived_w_delta = rmse(outputs[1].w - w_archived)
                archived_w_tolerance = (num["objective_atol_scale"] * reference_scale**2
                                        + num["objective_rtol"] * rmse(w_archived))
                agree = archived_w_delta <= archived_w_tolerance
                for i, ((steps, order, _), result) in enumerate(zip(experiments, outputs)):
                    comparison = outputs[i - 1] if i else None
                    auxiliary_rows.append({
                        "phase": phase, "schedule": name, "auxiliary_steps": steps, "schedule_order": order,
                        "refinement_axis": "schedule_quadrature" if i == len(outputs)-1 else ("rk4_steps" if i else "base"),
                        "augmented_rhs_evaluations": result.nfe, "terminal_x_reference_rmse": _finite(rmse(result.endpoint - ref)),
                        "w_rmse": _finite(rmse(result.w)), "q_rmse": _finite(rmse(result.q)),
                        "x_delta_previous": _finite(rmse(result.endpoint-comparison.endpoint)) if comparison else None,
                        "w_delta_previous": _finite(rmse(result.w-comparison.w)) if comparison else None,
                        "q_delta_previous": _finite(rmse(result.q-comparison.q)) if comparison else None,
                        "w_archived_same_grid_delta": _finite(archived_w_delta) if i == 1 else None,
                        "w_archived_same_grid_tolerance": _finite(archived_w_tolerance) if i == 1 else None,
                    })
                middle, high, fine = outputs[-3:]
                w_rk_delta, w_quad_delta = rmse(high.w - middle.w), rmse(fine.w - high.w)
                q_rk_delta, q_quad_delta = rmse(high.q - middle.q), rmse(fine.q - high.q)
                w_delta, q_delta = w_rk_delta + w_quad_delta, q_rk_delta + q_quad_delta
                local = []

                for n in n_grid:
                    archived_row = original_rows[phase][name, n]
                    endpoint = archived[f"{name}_{n}_endpoint"]
                    error = archived[f"{name}_{n}_error"]
                    if int(archived_row["actual_nfe"]) != n:
                        raise ValueError(f"{phase}/{name}/{n} archived NFE mismatch")
                    if not np.array_equal(endpoint - ref, error, equal_nan=True):
                        raise ValueError(f"{phase}/{name}/{n} archived errors do not match the common reference.")
                    tick = perf_counter()
                    refined_euler = euler(model, schedule_fine, z, n)
                    costs.append({"schedule": name, "phase": phase, "operation": "euler_quadrature_audit",
                                  "N": n, "schedule_order": fine_order, "rhs_evaluations": int(refined_euler.nfe),
                                  "extra_derivative_stages": 0, "seconds": perf_counter() - tick})
                    if refined_euler.nfe != n:
                        raise ValueError(f"{phase}/{name}/{n} refined NFE mismatch")
                    delta_euler = rmse(endpoint - refined_euler.endpoint)
                    roundoff = settings["roundoff_eps_multiplier"] * np.finfo(np.float64).eps * n * reference_scale
                    row, remaining, doubly_corrected = _metrics(
                        error, fine.w, fine.q, n, reference_floor + delta_euler + roundoff, w_delta, q_delta, fraction,
                    )
                    if "nonfinite_count" not in archived_row:
                        raise ValueError("Expected archived nonfinite sample count.")
                    row = {
                        "phase": phase, "schedule": name, "N": n, "actual_nfe": n,
                        "archived_nonfinite_count": int(archived_row["nonfinite_count"]),
                        "refined_nonfinite_count": int(np.sum(refined_euler.nonfinite)),
                        "reference_floor": reference_floor, "euler_schedule_refinement_rmse": _finite(delta_euler),
                        "roundoff_proxy": roundoff, **row,
                    }
                    last = local[-1] if local else None
                    for key in SERIES:
                        rate = _rate(last[f"{key}_rmse"], row[f"{key}_rmse"], n / last["N"]) if last else None
                        row[f"{key}_order_from_previous"] = rate
                        row[f"{key}_interval_resolved"] = bool(rate is not None and last[f"{key}_resolved"]
                                                               and row[f"{key}_resolved"])
                    local.append(row)
                    raw.update({f"{name}_{n}_error": error, f"{name}_{n}_leading_residual": remaining,
                                f"{name}_{n}_second_residual": doubly_corrected})
                residual_rows.extend(local)
                schedules[name] = {
                    "phase": phase, "theta": theta.tolist(),
                    "archived_w_agreement": bool(agree),
                    "w_rk_delta": _finite(w_rk_delta), "w_schedule_quadrature_delta": _finite(w_quad_delta),
                    "q_rk_delta": _finite(q_rk_delta), "q_schedule_quadrature_delta": _finite(q_quad_delta),
                    "auxiliary_states_finite": bool(all(
                        np.isfinite(getattr(result, key)).all() for result in outputs for key in ("endpoint", "w", "q")
                    )),
                    "windows": _order_windows(local, tolerance, consecutive),
                    "unresolved_rows": {key: sum(not row[f"{key}_resolved"] for row in local) for key in SERIES},
                }
                print(f"SECOND G1 {phase}/{name}: first resolved order-3 window "
                      f"{schedules[name]['windows']['second_residual']['first_supported_left_N']}", flush=True)

        supporting = {phase: [name for name in names
                             if schedules[name]["windows"]["second_residual"]["first_supported_left_N"] is not None]
                      for phase, names in SCHEDULES.items()}
        numeric_valid = (
            all(s["archived_w_agreement"] and s["auxiliary_states_finite"] for s in schedules.values())
            and all(row["archived_nonfinite_count"] == row["refined_nonfinite_count"] == 0
                    for row in residual_rows)
        )
        status = {
            "passed": numeric_valid and all(supporting.values()), "numeric_valid": numeric_valid,
            "samples": len(z), "supporting_third_order_groups": supporting,
            "reference_audit": ref_check, "schedules": schedules,
        }
        write_csv(output / "second_g1_convergence.csv", residual_rows)
        write_csv(output / "second_g1_auxiliary.csv", auxiliary_rows)
        write_csv(output / "second_g1_costs.csv", costs)
        np.savez_compressed(output / "raw" / "second_g1_arrays.npz", **raw)
        _figure(output, residual_rows)
        status["seconds"] = perf_counter() - started
        write_json(output / "second_g1_status.json", status)
        return status
