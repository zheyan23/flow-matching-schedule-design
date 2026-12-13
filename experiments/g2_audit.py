"""Summarize calibration effort without changing frozen fit selections."""

import csv
import json
from pathlib import Path

import numpy as np

from flow_schedule.protocol import write_csv


CRITERIA = {"LEAD": "J", "LEAD_TIME": "J", "LIP": "A2", "BOUND": "B", "DIRECT_N": "F_N"}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_objective_trace(trace_path, receipt):
    with trace_path.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    calls = receipt["calls"]
    if [int(row["call"]) for row in records] != list(range(1, calls + 1)):
        raise ValueError(f"Inconsistent objective call sequence in {trace_path}")
    values = [float(row["objective"]) if row["objective"] else None for row in records]
    finite = [value for value in values if value is not None]
    if min(finite, default=None) != receipt["fit_objective"]:
        raise ValueError(f"Trace and restart best objective disagree in {trace_path}")
    return values


def _audit_restart(receipt, cell, repeat, trace_path, validation_atol, validation_rtol):
    values = _read_objective_trace(trace_path, receipt)
    calls = receipt["calls"]
    n_prefix = calls * 4 // 5
    best = receipt["fit_objective"]
    best_prefix = min((value for value in values[:n_prefix] if value is not None), default=None)
    gain_tail = None if best is None or best_prefix is None else best_prefix - best
    val, refined_val = (receipt[key] for key in ("validation_objective", "validation_objective_refined"))
    val_change = None if val is None or refined_val is None else abs(val - refined_val)
    val_tolerance = None if refined_val is None else validation_atol + validation_rtol * abs(refined_val)
    selected = None if cell is None else receipt["restart"] == cell["restart"]
    selected_fit_check = cell.get("objective_resolution", {}).get("fit", {}) if selected else {}

    return {
        "repeat": repeat, "method": receipt["method"], "criterion": CRITERIA[receipt["method"]],
        "optimization_n": receipt["n_steps"], "restart": receipt["restart"], "selected": selected,
        "selection_status": None if cell is None else cell["selection_status"],
        "optimizer_success": receipt["optimizer_success"], "optimizer_status": receipt["optimizer_status"],
        "termination_reason": receipt["optimizer_message"], "calls": calls, "call_cap": receipt["call_cap"],
        "reached_call_cap": calls >= receipt["call_cap"], "nonfinite_calls": receipt["nonfinite_calls"],
        "first_fit_objective": values[0] if values else None, "best_fit_objective": best,
        "selected_call": receipt["selected_call"],
        "tail_calls": calls - n_prefix, "best_fit_before_tail": best_prefix,
        "tail_absolute_gain": gain_tail,
        "tail_fractional_gain": None if gain_tail is None or best_prefix == 0 else gain_tail / abs(best_prefix),
        "validation_objective": val, "validation_objective_refined": refined_val,
        "validation_refinement_abs_change": val_change, "validation_refinement_tolerance": val_tolerance,
        "validation_refinement_passed": bool(val_change is not None and val_change <= val_tolerance),
        "selected_fit_refined_objective": selected_fit_check.get("refined"),
        "selected_fit_refinement_abs_change": selected_fit_check.get("absolute_change"),
        "selected_fit_refinement_tolerance": selected_fit_check.get("threshold"),
        "selected_fit_refinement_passed": selected_fit_check.get("passed"),
        "coarse_refined_validation_selection_agrees": (
            cell.get("restart_choice_agrees_under_refinement") if selected else None
        ),
        "fit_seconds": receipt["fit_seconds"], "validation_seconds": receipt["validation_seconds"],
    }


def write_g2_audit(config, output_dir):
    """Write restart diagnostics from completed atomic receipts, including partial G2."""
    root = Path(output_dir)
    num = config["numerics"]
    rows = []
    for repeat in range(config["formal"]["repeats"]):
        directory = root / f"repeat_{repeat}"
        samples = directory / "fit_validation.npz"
        if not samples.exists():
            continue
        with np.load(samples) as archive:
            reference_moment = float(np.mean(np.sum(archive["validation_reference"] ** 2, axis=-1)))
        val_atol = num["objective_atol_scale"] * max(1.0, reference_moment)
        val_rtol = num["objective_rtol"]
        for cell_dir in sorted((directory / "optimization").glob("*")):
            selection = cell_dir / "selection.json"
            cell = _read_json(selection) if selection.exists() else None
            for path in sorted(cell_dir.glob("restart_[0-9].json")):
                receipt = _read_json(path)
                trace = cell_dir / receipt["trace"]
                row = _audit_restart(receipt, cell, repeat, trace, val_atol, val_rtol)
                row.update(case=config["case"]["id"], cell=cell_dir.name,
                           trace=trace.relative_to(root).as_posix())
                rows.append(row)
    if rows:
        directory = root / "g2_report"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "optimizer_audit.csv"
        partial = path.with_suffix(".tmp")
        write_csv(partial, rows)
        partial.replace(path)
    return rows

