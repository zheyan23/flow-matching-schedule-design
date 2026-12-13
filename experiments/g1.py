"""Pre-fit and post-fit GMM convergence and resolution checks."""

from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.plot_style import METHOD_COLORS
from flow_schedule.gmm import GMM
from flow_schedule.objectives import bound, euler, leading, lip
from flow_schedule.protocol import rng, sobol_candidates, write_csv, write_json
from flow_schedule.schedule import Schedule, ScheduleValues


class _BlockSchedule(Schedule):
    """Bound quadrature temporaries on long G1 grids with unchanged time nodes."""

    def evaluate(self, t):
        if np.size(t) <= 8192:
            return super().evaluate(t)
        evaluate = super().evaluate
        blocks = [evaluate(t[start:start + 8192]) for start in range(0, len(t), 8192)]
        return ScheduleValues(**{
            name: np.concatenate([getattr(block, name) for block in blocks])
            for name in ScheduleValues.__dataclass_fields__
        })


def rmse(vectors):
    return float(np.sqrt(np.mean(np.sum(vectors**2, axis=-1))))


def objective_check(label, name, coarse, fine, config, reference_moment):
    num = config["numerics"]
    delta = abs(fine - coarse)
    limit = num["objective_atol_scale"] * max(1, reference_moment) + num["objective_rtol"] * abs(fine)
    return {
        "schedule": label, "objective": name, "coarse": coarse, "fine": fine,
        "absolute_change": delta, "threshold": limit, "passed": bool(delta <= limit),
    }


def convergence_figures(output, rows, raw, names, vector_steps, phase="pre-fit", case_id="GMM-MAIN"):
    fig, grid = plt.subplots(2, 2, figsize=(9.4, 7.3), layout="constrained")
    palette = ("tab:blue", "tab:orange", "tab:green")
    colors = {name: METHOD_COLORS.get(name, color) for name, color in zip(names, palette)}
    series = [
        ("endpoint_rmse", r"Euler endpoint RMSE"),
        ("corrected_rmse", r"Leading-corrected residual RMSE"),
        ("abs_scaled_gap", r"$|4N^2 F_N-J|$"),
    ]
    for ax, (key, ylabel), order in zip(grid.flat, series, (1, 2, 1)):
        selected = [row for row in rows if row["schedule"] == names[0]]
        n = np.array([row["N"] for row in selected])
        guide = selected[0][key] * (n / n[0]) ** -order
        for name in names:
            values = [row for row in rows if row["schedule"] == name]
            ax.loglog(n, [row[key] for row in values], "o-", label=name, color=colors[name], base=2)
            if key == "corrected_rmse":
                ax.loglog(n, [row["corrected_floor"] for row in values], ":", color=colors[name],
                          label=f"{name} floor", alpha=0.55, base=2)
                unresolved = [row for row in values if row["unresolved_corrected"]]
                if unresolved:
                    ax.plot([row["N"] for row in unresolved], [row[key] for row in unresolved], "o",
                            color=colors[name], markerfacecolor="white", label=f"{name} unresolved")
        ax.loglog(n, guide, "--", color="0.4", label=rf"$N^{{-{order}}}$", base=2)
        ticks = n if len(n) <= 9 else n[::2]
        ax.set(xlabel="Euler updates (NFE)", ylabel=ylabel, xticks=ticks, xticklabels=ticks)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    last_ax = grid[1, 1]
    for name in names:
        values = [row for row in rows if row["schedule"] == name]
        n = [row["N"] for row in values]
        last_ax.semilogx(n, [row["scaled_mse"] for row in values], "o-", label=name, color=colors[name], base=2)
        last_ax.axhline(values[0]["J"], linestyle="--", color=colors[name], alpha=0.55)
    last_ax.set(xlabel="Euler updates (NFE)", ylabel=r"$4N^2 F_N$ (dashed $J$)", xticks=ticks, xticklabels=ticks)
    last_ax.grid(alpha=0.25)
    last_ax.legend(fontsize=8)
    fig.suptitle(f"{case_id} {phase} G1 · float64 CPU")
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"convergence.{suffix}", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(len(names), len(vector_steps), figsize=(8, 3.5 * len(names)), squeeze=False,
                             layout="constrained")
    for i, name in enumerate(names):
        for j, n in enumerate(vector_steps):
            ax = axes[i, j]
            observed = raw[f"{name}_{n}_error"]
            predicted = raw[f"{name}_{n}_prediction"]
            for k, color in enumerate(("tab:blue", "tab:orange")):
                ax.scatter(predicted[:, k], observed[:, k], s=5, alpha=0.38, color=color,
                           label=f"Coordinate {k + 1}", rasterized=True)
            limits = [min(np.min(observed), np.min(predicted)), max(np.max(observed), np.max(predicted))]
            ax.plot(limits, limits, "--", color="0.35", linewidth=1)
            ax.set(title=f"{name}, N={n}", xlabel="Leading prediction", ylabel="Euler error",
                   aspect="equal")
            ax.legend(fontsize=8)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"vector_prediction.{suffix}", dpi=220)
    plt.close(fig)


def run_g1(config, output, *, selected=None, prefit_directory=None, inputs=None):
    start = perf_counter()
    model = GMM(p=config["case"]["p"], rho=config["case"]["rho"])
    settings = config["g1"]
    step_counts = settings["steps"] + (settings.get("prefit_extra_steps", []) if selected is None else [])
    num = config["numerics"]
    z = rng(config, "g1").standard_normal((settings["samples"], 2))
    marginal_rng = rng(config, "g1_marginal")
    eta = marginal_rng.standard_normal(z.shape)
    component = np.where(marginal_rng.random(len(z)) < model.p, 1.0, -1.0)
    candidates = sobol_candidates(config)
    choices = {
        "identity": np.zeros(4),
        "sobol_000": candidates[0],
        "box_edge": np.array(settings["box_edge_probe"], dtype=np.float64),
    }
    if selected is None:
        write_csv(output / "sobol_seed_bank.csv", [
            {"candidate": identifier, **dict(zip(("u1", "u2", "v1", "v2"), values))}
            for identifier, values in [("identity", choices["identity"]),
                                       *((f"sobol_{i:03d}", values) for i, values in enumerate(candidates))]
        ])
        names = ("identity", "sobol_000")
    else:
        choices = {method: np.asarray(theta, dtype=np.float64) for method, theta in selected.items()}
        names = tuple(choices)

    started = perf_counter()
    if prefit_directory is None:
        coarse_ref = model.quantile(1.0, z, xtol=num["quantile_xtol"], rtol=num["quantile_rtol"])
        ref = model.quantile(1.0, z, xtol=num["reference_refined_xtol"], rtol=num["reference_refined_rtol"])
        quantile_seconds = perf_counter() - started
        started = perf_counter()
        chunk_size = settings["ode_chunk_size"]
        ode_ref = np.concatenate([
            model.ode_reference(z[i:i + chunk_size], times=[1.0], rtol=num["ode_rtol"], atol=num["ode_atol"])[0]
            for i in range(0, len(z), chunk_size)
        ])
        reference_costs = [{"operation": "two_quantile_references", "seconds": quantile_seconds},
                           {"operation": "DOP853_reference", "seconds": perf_counter() - started}]
    else:
        with np.load(prefit_directory / "raw" / "g1_arrays.npz") as cached:
            if not np.array_equal(z, cached["z"]):
                raise ValueError("Pre-fit G1 references must match the fixed G1 initial conditions.")
            ref, coarse_ref, ode_ref = (cached[key] for key in ("reference", "reference_coarse", "reference_dop853"))
        reference_costs = [{"operation": "reused_prefit_references", "seconds": perf_counter() - started}]
    ref_delta = max(rmse(ref - coarse_ref), rmse(ref - ode_ref))
    reference_moment = rmse(ref) ** 2
    reference_scale = max(1.0, np.sqrt(reference_moment))
    raw = {"z": z, "reference": ref, "reference_coarse": coarse_ref, "reference_dop853": ode_ref,
           "marginal_eta": eta, "marginal_component": component, "sobol_candidates": candidates}
    objective_rows, rows, costs, summaries = [], [], [], []

    for label, theta in choices.items():
        schedule = _BlockSchedule(theta, order=config["schedule"]["quadrature"])
        schedule_refined = _BlockSchedule(theta, order=config["schedule"]["refined_quadrature"])
        started = perf_counter()
        coarse = leading(model, schedule, z, steps=num["aux_steps"])
        fine = leading(model, schedule, z, steps=num["aux_refined_steps"])
        qfine = leading(model, schedule_refined, z, steps=num["aux_refined_steps"])
        t_w = perf_counter() - started
        raw.update({f"{label}_theta": theta, f"{label}_w": fine.w, f"{label}_w_coarse": coarse.w,
                    f"{label}_w_refined_schedule": qfine.w, f"{label}_augmented_endpoint": fine.endpoint,
                    f"{label}_augmented_endpoint_coarse": coarse.endpoint})
        w_delta = rmse(fine.w - coarse.w) + rmse(qfine.w - fine.w)
        j_delta = abs(fine.value - coarse.value) + abs(qfine.value - fine.value)
        objective_rows.append(objective_check(label, "J", coarse.value, fine.value, config, reference_moment))
        objective_rows.append(objective_check(label, "J_schedule", fine.value, qfine.value, config, reference_moment))

        started = perf_counter()
        a2 = lip(model, schedule, eta, component, nodes=num["lip_nodes"])
        a2_fine = lip(model, schedule, eta, component, nodes=num["lip_refined_nodes"])
        b = bound(model, schedule, eta, component, steps=num["bound_steps"])
        b_fine = bound(model, schedule, eta, component, steps=num["bound_refined_steps"])
        t_marginal = perf_counter() - started
        objective_rows.extend([
            objective_check(label, "A2", a2.value, a2_fine.value, config, reference_moment),
            objective_check(label, "B", b.value, b_fine.value, config, reference_moment),
        ])
        raw.update({f"{label}_A2_per_sample": a2_fine.per_sample,
                    f"{label}_B_acceleration_squared": b_fine.acceleration_squared,
                    f"{label}_B_time": b_fine.time, f"{label}_Lambda": b_fine.amplification})
        # Delta-method scale on the latent samples shared across the B quadrature grid.
        rms = np.sqrt(b_fine.acceleration_squared.mean(axis=1))
        times = b_fine.time
        intervals = np.diff(times) * (b_fine.amplification[:-1] + b_fine.amplification[1:]) / 2
        exponent = np.r_[np.cumsum(intervals[::-1])[::-1], 0.0]
        factor = np.divide(np.exp(exponent), 2 * rms, out=np.zeros_like(rms), where=rms > 0)
        b_influence = np.trapezoid(b_fine.acceleration_squared * factor[:, None], times, axis=0)
        lead_norm = np.sqrt(fine.value)
        se_b = np.std(b_influence, ddof=1) / np.sqrt(len(z))
        se_lead = np.std(fine.per_sample, ddof=1) / (2 * lead_norm * np.sqrt(len(z))) if lead_norm else 0
        inequality_ok = b_fine.value - lead_norm >= -1.96 * np.hypot(se_b, se_lead)
        endpoint_delta = rmse(fine.endpoint - ref)
        summaries.append({
            "schedule": label, "theta": theta.tolist(), "J": fine.value, "sqrt_J": lead_norm,
            "A2": a2_fine.value, "B": b_fine.value, "B_se_delta_method": se_b,
            "sqrt_J_se_delta_method": se_lead, "bound_check": bool(inequality_ok),
            "augmented_endpoint_rmse": endpoint_delta, "refined_w_disagreement_rmse": w_delta,
        })
        costs.extend([
            {"schedule": label, "operation": "three_augmented_solves", "seconds": t_w,
             "velocity_batches": coarse.nfe + fine.nfe + qfine.nfe},
            {"schedule": label, "operation": "A2_B_quadrature_checks", "seconds": t_marginal},
        ])
        if label == "box_edge":
            continue

        last = None
        for n in step_counts:
            started = perf_counter()
            sampled = euler(model, schedule, z, n)
            sampled_refined = euler(model, schedule_refined, z, n)
            costs.append({"schedule": label, "operation": f"euler_and_schedule_refinement_N{n}",
                          "seconds": perf_counter() - started, "velocity_batches": sampled.nfe + sampled_refined.nfe})
            error = sampled.endpoint - ref
            prediction = -fine.w / (2 * n)
            corrected = error - prediction
            raw.update({f"{label}_{n}_endpoint": sampled.endpoint, f"{label}_{n}_error": error,
                        f"{label}_{n}_prediction": prediction, f"{label}_{n}_corrected": corrected,
                        f"{label}_{n}_nonfinite": sampled.nonfinite, f"{label}_{n}_max_norm": sampled.max_norm})
            root_f, root_res = rmse(error), rmse(corrected)
            f_n = root_f**2
            scaled_gap = 4 * n**2 * f_n - fine.value
            euler_delta = rmse(sampled.endpoint - sampled_refined.endpoint)
            roundoff = settings["roundoff_eps_multiplier"] * np.finfo(np.float64).eps * n * reference_scale
            error_floor = ref_delta + euler_delta + roundoff
            floor = error_floor + w_delta / (2 * n)
            gap_floor = 4 * n**2 * (2 * root_f * error_floor + error_floor**2) + j_delta
            sample_scale = np.maximum(1.0, np.maximum(np.linalg.norm(z, axis=1), np.linalg.norm(ref, axis=1)))
            row = {
                "schedule": label, "N": n, "actual_nfe": sampled.nfe, "F_N": f_n,
                "endpoint_rmse": root_f, "prediction_rmse": rmse(prediction), "corrected_rmse": root_res,
                "relative_vector_residual": root_res / root_f if root_f > 0 else None,
                "J": fine.value, "scaled_mse": 4 * n**2 * f_n, "scaled_gap": scaled_gap,
                "abs_scaled_gap": abs(scaled_gap),
                "endpoint_floor": error_floor, "corrected_floor": floor, "scaled_gap_floor": gap_floor,
                "unresolved_endpoint": bool(error_floor > settings["max_floor_fraction"] * root_f),
                "unresolved_corrected": bool(floor > settings["max_floor_fraction"] * root_res),
                "unresolved_scaled_gap": bool(gap_floor > settings["max_floor_fraction"] * abs(scaled_gap)),
                "nonfinite_count": int(sampled.nonfinite.sum()),
                "large_norm_count": int(np.sum(sampled.max_norm > num["max_norm_factor"] * sample_scale)),
            }
            for metric, flag in (("endpoint_rmse", "unresolved_endpoint"),
                                 ("corrected_rmse", "unresolved_corrected"),
                                 ("abs_scaled_gap", "unresolved_scaled_gap")):
                rate = None
                if last and not (last[flag] or row[flag]) and last[metric] > 0 and row[metric] > 0:
                    rate = np.log(last[metric] / row[metric]) / np.log(n / last["N"])
                row[f"{metric}_order_from_previous"] = rate
            rows.append(row)
            last = row

    slope_checks, first_windows = {}, {}
    for name in names:
        longest = current = 0
        first_windows[name] = None
        for row in (item for item in rows if item["schedule"] == name):
            rate = row["corrected_rmse_order_from_previous"]
            current = current + 1 if rate is not None and abs(rate - 2) <= settings["residual_order_tolerance"] else 0
            longest = max(longest, current)
            if current == settings["consecutive_resolved_intervals"] and first_windows[name] is None:
                first_windows[name] = row["N"] // 2**current
        slope_checks[name] = longest
    numerical_passed = all(
        row["actual_nfe"] == row["N"] and row["nonfinite_count"] == 0 and not row["unresolved_corrected"]
        for row in rows
    )
    convergence_passed = numerical_passed and all(first is not None for first in first_windows.values())
    relevant = {"LEAD": "J", "BOUND": "B", "LIP": "A2"}
    selecting_checks = (r for r in objective_rows if selected is None or
                        r["objective"] in ("J", "J_schedule", relevant[r["schedule"]]))
    # The directional expansion is tested for every post-fit schedule. A near-two
    # slope is supporting evidence, while resolution and correctness are the gate.
    passed = (numerical_passed and (selected is not None or convergence_passed)
              and all(r["passed"] for r in selecting_checks) and all(s["bound_check"] for s in summaries))
    costs += reference_costs
    write_csv(output / "g1_convergence.csv", rows)
    write_csv(output / "objective_refinement.csv", objective_rows)
    write_csv(output / "g1_cost.csv", costs)
    np.savez_compressed(output / "raw" / "g1_arrays.npz", **raw)
    phase = "pre-fit" if selected is None else "post-fit"
    convergence_figures(output, rows, raw, names, settings["vector_plot_steps"], phase, config["case"]["id"])
    status = {
        "passed": passed, "convergence_passed": convergence_passed, "samples": len(z),
        "reference_coordinate_max_abs_dop853_difference": float(np.abs(ref - ode_ref).max()),
        "reference_rmse_dop853_difference": rmse(ref - ode_ref), "reference_floor_rmse": ref_delta,
        "resolved_second_order_intervals": slope_checks, "schedule_checks": summaries,
        "first_supported_second_order_left_N": first_windows,
        "phase": phase, "inputs": inputs,
        "elapsed_seconds": perf_counter() - start,
    }
    write_json(output / "g1_status.json", status)
    print(f"G1 gate passed={passed}, residual convergence={convergence_passed}, seconds={status['elapsed_seconds']:.3f}")
    return passed
