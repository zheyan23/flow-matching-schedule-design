"""Recreate the final report's three numeric appendix tables as CSV files."""

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("MAIN", "SYM", "HARD")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def convergence_windows(source):
    records = read_csv(source / "gmm" / "g1_selection_and_resolution.csv")
    schedules = ("identity", "sobol_000", "LEAD", "BOUND", "LIP")
    windows = {
        (row["case"], row["schedule"]): row["first_supported_second_order_left_N"]
        for row in records
    }
    yield ("Model", "Identity", "Sobol", "LEAD", "BOUND", "LIP")
    for model in MODELS:
        yield (model, *(windows[f"GMM-{model}", name] or "—" for name in schedules))


def ac32_parameters(source):
    directory = source / "ac32"
    candidates = json.loads((directory / "candidates.json").read_text(encoding="utf-8"))
    selection = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    yield ("Candidate", "u1", "u2", "v1", "v2")
    for label, method in (("A", "LEAD"), ("B", "DIRECT_8"), ("C", "DIRECT_16")):
        index = selection["selected"][method]
        theta = candidates[index]
        if len(theta) != 4 or theta != selection["theta"][method]:
            raise ValueError(f"Candidate {index} differs from the recorded {method} schedule.")
        yield (label, *(f"{value:.6f}" for value in theta))


def offline_runtime(source):
    records = read_csv(source / "gmm" / "g2_calibration_reuse_costs.csv")
    columns = (
        "LEAD_fit_seconds",
        "LEAD_calibration_and_audits_seconds",
        "DIRECT_all_budgets_fit_seconds",
        "DIRECT_all_budgets_calibration_and_audits_seconds",
    )
    yield ("Model", "LEAD fit (s)", "LEAD with checks (s)",
           "DIRECT_N fit (s)", "DIRECT_N with checks (s)")
    for model in MODELS:
        repeats = [row for row in records if row["case"] == f"GMM-{model}"]
        if sorted(int(row["repeat"]) for row in repeats) != [0, 1, 2]:
            raise ValueError(f"Expected three calibration repeats for {model}.")
        ranges = []
        for column, digits in zip(columns, (0, 0, 1, 1)):
            times = [float(row[column]) for row in repeats]
            ranges.append(f"{min(times):.{digits}f}–{max(times):.{digits}f}")
        yield (model, *ranges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "report_data")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "report_tables")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    for table in (convergence_windows, ac32_parameters, offline_runtime):
        path = args.output / f"{table.__name__}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream).writerows(table(args.results))
        print(path)


if __name__ == "__main__":
    main()
