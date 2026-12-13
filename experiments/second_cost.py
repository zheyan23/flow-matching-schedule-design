"""Matched offline timing for the leading and next-order augmented integrators."""

from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.g3 import _read_json
from experiments.gmm_utils import _peak_rss_mib
from flow_schedule.gmm import GMM
from flow_schedule.objectives import leading
from flow_schedule.protocol import write_csv, write_json
from flow_schedule.schedule import Schedule
from flow_schedule.second import second


def run_second_cost(config, formal, output):
    """Time the same RK4 grid and archived states for two predefined schedules."""
    formal = Path(formal)
    bank = _read_json(formal / "candidate_bank.json")
    frozen = _read_json(formal / "candidate_bank_selected.json")["methods"]
    by_id = {item["id"]: item for item in bank["candidates"]}
    scenarios = {"identity": bank["candidates"][0], "archived_G3_LEAD": by_id[frozen["LEAD"]["candidate"]]}
    with np.load(formal / "raw" / "g3" / "diagnostic_draws.npz") as archive:
        z = archive["noise"]
    steps = config["second"]["ranking"]["q_steps"]
    model = GMM(p=config["case"]["p"], rho=config["case"]["rho"])
    rows, summaries = [], []
    for scenario, candidate in scenarios.items():
        schedule = Schedule(candidate["theta"], order=config["schedule"]["quadrature"])
        functions = {"LEAD": leading, "SECOND": second}
        warm = {method: integrate(model, schedule, z, steps=steps) for method, integrate in functions.items()}
        def rms_difference(a, b):
            return float(np.sqrt(np.mean(np.sum((a-b)**2, axis=-1))))

        for repeat in range(3):
            sequence = list(functions) if repeat % 2 == 0 else list(reversed(functions))
            for method in sequence:
                start = perf_counter()
                result = functions[method](model, schedule, z, steps=steps)
                seconds = perf_counter() - start
                if result.nfe != 4 * steps:
                    raise ValueError("Matched solver timing failed the RK4 call count")
                extra = result.nfe if method == "SECOND" else 0
                rows.append({
                    "scenario": scenario, "candidate": candidate["id"], "repeat": repeat, "method": method,
                    "samples": len(z), "rk4_steps": steps, "rhs_batch_calls": result.nfe, "seconds": seconds,
                    "material_derivative_batch_calls": extra, "hessian_action_batch_calls": extra,
                    "terminal_array_bytes": result.endpoint.nbytes + result.w.nbytes
                    + (result.q.nbytes if method == "SECOND" else 0),
                    "added_online_nfe": 0,
                })
        medians = {method: float(np.median([row["seconds"] for row in rows
                                           if row["scenario"] == scenario and row["method"] == method]))
                   for method in functions}
        summaries.append({
            "scenario": scenario, "candidate": candidate["id"], "samples": len(z), "rk4_steps": steps,
            "lead_median_seconds": medians["LEAD"], "second_median_seconds": medians["SECOND"],
            "additional_median_seconds": medians["SECOND"] - medians["LEAD"],
            "second_to_lead_time_ratio": medians["SECOND"] / medians["LEAD"],
            "terminal_w_difference_rmse": rms_difference(warm["LEAD"].w, warm["SECOND"].w),
            "terminal_endpoint_difference_rmse": rms_difference(warm["LEAD"].endpoint, warm["SECOND"].endpoint),
        })
    write_csv(output / "matched_aux_timing.csv", rows)
    write_csv(output / "matched_aux_summary.csv", summaries)
    write_json(output / "matched_aux_status.json", {
        "status": "completed", "process_peak_rss_mib": _peak_rss_mib(), "results": summaries,
    })
