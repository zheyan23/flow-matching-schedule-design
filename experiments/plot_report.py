"""Regenerate the five final report figures from the archived numerical results."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr

from flow_schedule.schedule import Schedule

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


ROOT = Path(__file__).resolve().parents[1]
GMM_BUDGETS = (4, 8, 16, 32, 64, 128, 256)
AC32_BUDGETS = (8, 16, 32, 64)
RANKING_BUDGETS = (4, 8, 16, 32, 64)
COLORS = {
    "ORIGINAL": "#5d6369",
    "LIP": "#009e73",
    "BOUND": "#a6683d",
    "LEAD": "#0072b2",
    "DIRECT_N": "#d55e00",
    "DIRECT16_TRANSFER": "#7863ad",
    "LEAD_TIME": "#9a5fa7",
    "SECOND": "#a73e98",
}
STYLES = {
    "ORIGINAL": ("ORIGINAL", "-", "s"),
    "LIP": ("LIP", "-", "v"),
    "BOUND": ("BOUND", "-", "^"),
    "LEAD": ("LEAD", "-", "o"),
    "DIRECT_N": (r"DIRECT$_N$", "--", "D"),
    "DIRECT16_TRANSFER": (r"DIRECT$_{16}$ transfer", ":", "P"),
    "SECOND": ("SECOND", "-", "^"),
}


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def budget_grid(rows, key, expected):
    rows = sorted(rows, key=lambda row: int(row[key]))
    if tuple(int(row[key]) for row in rows) != tuple(expected):
        raise ValueError(f"Expected unique rows at all budgets {expected} for {key}")
    return rows


def column(rows, key):
    return np.asarray([float(row[key]) for row in rows])


def style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(color="#d7dce0", linewidth=0.55)


def budget_axis(axis, budgets, labels=None, xlabel="Online NFE"):
    axis.set_xscale("log", base=2)
    axis.set_xticks(budgets, labels if labels is not None else [str(n) for n in budgets])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_xlabel(xlabel)


def method_curve(axis, budgets, values, method):
    label, linestyle, marker = STYLES[method]
    color = COLORS[method]
    axis.plot(
        budgets, values, label=label, color=color, linestyle=linestyle, marker=marker,
        markerfacecolor="white" if method == "DIRECT_N" else color,
        markersize=3.5, markeredgewidth=0.9, linewidth=1.45,
        zorder=4 if method == "DIRECT_N" else 3,
    )


def order_guide(axis, start, end, height, order, *, label_fraction=1.0, label_offset=(2, -3)):
    axis.plot([start, end], [height, height * (end / start) ** -order],
              color="0.5", linestyle="--", linewidth=0.75)
    label_x = start * (end / start) ** label_fraction
    label_y = height * (label_x / start) ** -order
    axis.annotate(rf"$N^{{-{order}}}$", (label_x, label_y), xytext=label_offset,
                  textcoords="offset points", color="0.38", fontsize=7)


def error_diagnostics(data):
    figure, (main, hard) = plt.subplots(1, 2, figsize=(6.5, 2.45), layout="constrained")
    archive = read_rows(data / "gmm" / "second_g1_convergence.csv")
    rows = budget_grid([row for row in archive if row["phase"] == "post-fit"
                        and row["schedule"] == "LEAD"], "N", 2 ** np.arange(5, 13))
    budgets = column(rows, "N")
    for key, label, method in (("endpoint", "Endpoint", "ORIGINAL"),
                                ("leading_residual", "1-term resid.", "LEAD"),
                                ("second_residual", "2-term resid.", "SECOND")):
        values = column(rows, f"{key}_rmse")
        resolved = np.array([row[f"{key}_resolved"] == "True" for row in rows])
        color, marker = COLORS[method], STYLES[method][2]
        main.plot(budgets, np.where(resolved, values, np.nan), label=label,
                  color=color, marker=marker, markersize=3.5, linewidth=1.45)
        main.plot(budgets[~resolved], values[~resolved], color=color, marker=marker,
                  markerfacecolor="white", markersize=5, linestyle="none")
        if not resolved[-1]:
            main.annotate("unresolved", (budgets[-1], values[-1]), xytext=(-6, 23),
                          textcoords="offset points", ha="right", color=color,
                          arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6})
    main.plot(budgets, column(rows, "second_residual_floor"), label="Num. floor",
              color="0.4", linestyle=":", linewidth=1.1)
    for order, height in enumerate((4e-3, 3e-5, 1.2e-6), start=1):
        order_guide(main, 128, 1024, height, order)
    budget_axis(main, (32, 128, 512, 2048, 4096), xlabel="Euler steps / NFE")
    main.set(title="(a) MAIN: fitted LEAD", ylabel="Vector RMSE", ylim=(1.5e-12, 2.0))
    main.set_yscale("log")
    main.set_yticks(10.0 ** np.arange(-10, 1, 2))
    main.legend(ncols=2, loc="upper right", columnspacing=0.8, handlelength=1.3)

    archive = [row for row in read_rows(data / "gmm" / "g1_convergence.csv")
               if row["case"] == "GMM-HARD"]
    for phase, schedule, label, color, marker, last_power in (
        ("pre-fit", "identity", "Pre-fit identity", COLORS["ORIGINAL"], "s", 18),
        ("pre-fit", "sobol_000", "Pre-fit Sobol", "#cc79a7", "^", 18),
        ("post-fit", "LEAD", "Post-fit LEAD", COLORS["LEAD"], "o", 12),
    ):
        rows = budget_grid([row for row in archive if row["phase"] == phase
                            and row["schedule"] == schedule], "N", 2 ** np.arange(5, last_power + 1))
        hard.plot(column(rows, "N"), column(rows, "corrected_rmse"), label=label,
                  color=color, marker=marker, markersize=3.5, linewidth=1.45)
    resolution = read_rows(data / "gmm" / "g1_selection_and_resolution.csv")
    onset = {int(row["first_supported_second_order_left_N"]) for row in resolution
             if row["case"] == "GMM-HARD" and row["phase"] == "pre-fit"}
    start, = onset
    hard.axvspan(start, 2 ** 18, color="#dfe3e7", alpha=0.55, zorder=0)
    hard.axvline(start, color="0.62", ls=":", lw=0.6)
    hard.text(start * 1.12, 1.1e-3, "Pre-fit\nnear-$N^{-2}$\nwindow", fontsize=7, color="0.35")
    order_guide(hard, 64, 1024, 1.5e-3, 2, label_fraction=0.8, label_offset=(4, 4))
    order_guide(hard, start, 2 ** 18, 6e-5, 2, label_fraction=0.49, label_offset=(4, -14))
    powers = (5, 8, 11, 15, 18)
    budget_axis(hard, [2**p for p in powers], [rf"$2^{{{p}}}$" for p in powers],
                xlabel="Euler steps / NFE")
    hard.set(title="(b) HARD: schedule-dependent onset", ylabel="Leading-corrected RMSE")
    hard.set_yscale("log")
    hard.set_yticks(10.0 ** np.arange(-6, 1, 2))
    hard.legend(loc="upper right", handlelength=1.4)
    return figure


def gmm_performance(data):
    archive = read_rows(data / "gmm" / "g2_summary.csv")
    figure, axes = plt.subplots(1, 3, figsize=(6.5, 2.45), sharey=True, layout="constrained")
    methods = ("ORIGINAL", "LIP", "BOUND", "LEAD", "DIRECT_N")
    cases = ("MAIN", "SYM", "HARD")
    for axis, case, letter in zip(axes, cases, "abc", strict=True):
        for method in methods:
            rows = budget_grid([row for row in archive if row["case"] == f"GMM-{case}"
                                and row["method"] == method], "NFE", GMM_BUDGETS)
            if any(int(row["repeats"]) != 3 or int(row["flagged_repeats"]) for row in rows):
                raise ValueError(f"Unexpected calibration status for {case} {method}")
            axis.fill_between(GMM_BUDGETS, column(rows, "rmse_min"), column(rows, "rmse_max"),
                              color=COLORS[method], alpha=0.13, linewidth=0)
            method_curve(axis, GMM_BUDGETS, column(rows, "rmse_mean"), method)
        budget_axis(axis, GMM_BUDGETS)
        axis.set_yscale("log")
        axis.set_title(f"({letter}) {case}")
    axes[0].set_ylabel("Paired endpoint RMSE")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, ncols=len(methods), loc="outside lower center")
    return figure


def ac32_results(data):
    archive = read_rows(data / "ac32" / "summary.csv")
    figure, (test, cal16, cal64) = plt.subplots(1, 3, width_ratios=(1.2, 1, 1),
                                               figsize=(6.5, 2.65), layout="constrained")
    methods = ("ORIGINAL", "LEAD", "DIRECT_N", "DIRECT16_TRANSFER")
    for method in methods:
        rows = budget_grid([row for row in archive if row["method"] == method],
                           "nfe", AC32_BUDGETS)
        method_curve(test, AC32_BUDGETS, column(rows, "rmse"), method)
    budget_axis(test, AC32_BUDGETS)
    test.set(yscale="log", ylim=(0.021, 0.35), title="(a) Independent test",
             ylabel="Paired endpoint RMSE")
    test.set_yticks((0.03, 0.06, 0.1, 0.2, 0.3), ("0.03", "0.06", "0.1", "0.2", "0.3"))
    test.yaxis.set_minor_locator(NullLocator())
    handles, labels = test.get_legend_handles_labels()
    figure.legend(handles, labels, ncols=len(methods), loc="outside lower center")

    archive = read_rows(data / "ac32" / "calibration_objectives.csv")
    for axis, nfe, letter in ((cal16, 16, "b"), (cal64, 64, "c")):
        rows = budget_grid([row for row in archive if int(row["nfe"]) == nfe],
                           "candidate", range(17))
        # AC32 stores both objectives as averages per spatial coordinate.
        x, y = column(rows, "scaled_F_N"), column(rows, "J")
        axis.plot([0, 65], [0, 65], "--", color="#a0a5aa", linewidth=0.8)
        axis.scatter(x, y, s=13, color="#808b96", edgecolors="white", linewidths=0.3)
        lead, direct = np.argmin(y), np.argmin(x)
        for rank, method, marker, size in ((direct, "DIRECT_N", "D", 53), (lead, "LEAD", "o", 45)):
            axis.scatter(x[rank], y[rank], marker=marker, s=size, facecolors="none",
                         edgecolors=COLORS[method], linewidth=1.15, zorder=4)
        if lead == direct:
            markers = [(lead, r"$\min\,\overline{J}=\min\,\overline{F}_N$", (15, -10), "0.35")]
        else:
            markers = [(lead, r"$\min\,\overline{J}$", (14, 10), COLORS["LEAD"]),
                       (direct, r"$\min\,\overline{F}_N$", (15, -14), COLORS["DIRECT_N"])]
        for rank, label, offset, color in markers:
            axis.annotate(label, (x[rank], y[rank]), xytext=offset, textcoords="offset points",
                          color=color, fontsize=7, arrowprops={"arrowstyle": "-", "color": color,
                                                              "lw": 0.55, "shrinkB": 3})
        correlation = spearmanr(x, y).statistic
        axis.text(0.96, 0.985, rf"$\rho_S={correlation:.3f}$", transform=axis.transAxes,
                  ha="right", va="top")
        axis.set(xlabel=r"$4N^2\overline{F}_N$", title=rf"({letter}) Calibration, $N={nfe}$",
                 xlim=(0, 65), ylim=(0, 96), yticks=(0, 30, 60, 90))
    cal16.set_ylabel(r"$\overline{J}$")
    cal64.tick_params(labelleft=False)
    return figure


def schedule_shapes(data):
    main = {row["cell"]: [float(row[key]) for key in ("u1", "u2", "v1", "v2")]
            for row in read_rows(data / "gmm" / "main_repeat_0_schedules.csv")}
    with (data / "ac32" / "selection.json").open(encoding="utf-8") as stream:
        ac32 = json.load(stream)["theta"]
    cases = (
        ("MAIN", {"ORIGINAL": main["ORIGINAL"], "LEAD": main["LEAD"],
                  "LEAD_TIME": main["LEAD_TIME"], "DIRECT_N": main["DIRECT_N:16"]}),
        ("AC32", {"ORIGINAL": [0.0] * 4, "LEAD": ac32["LEAD"], "DIRECT_N": ac32["DIRECT_16"]}),
    )
    figure, axes = plt.subplots(2, 2, sharex=True, figsize=(6.5, 3.95), layout="constrained")
    time = np.linspace(0.0, 1.0, 401)
    styles = {"ORIGINAL": ("ORIGINAL", "--"), "LEAD": ("LEAD", "-"),
              "LEAD_TIME": ("LEAD_TIME", "-."), "DIRECT_N": ("DIRECT 16", ":")}
    for (time_axis, scale_axis), (case, coefficients) in zip(axes, cases, strict=True):
        for method, theta in coefficients.items():
            schedule = Schedule(theta, order=64).evaluate(time)
            label, style = styles[method]
            for values, axis in ((schedule.s, time_axis), (schedule.c, scale_axis)):
                axis.plot(time, values, color=COLORS[method], linestyle=style, label=label, linewidth=1.5)
            if case == "MAIN" and method == "LEAD":
                ideal_scale = ((1 - schedule.s)**2 + schedule.s**2) ** -0.5
                scale_axis.plot(time, ideal_scale, color="0.25", linewidth=1.1,
                                linestyle=(0, (0, 3.2 / 1.1)), dash_capstyle="round",
                                label="Ideal scale")
        time_axis.set(ylabel=case + "\n" + r"Base time $s(t)$", ylim=(-0.03, 1.03),
                      yticks=np.linspace(0.0, 1.0, 6))
        scale_axis.set_ylabel(r"Scale $c(t)$")
    axes[0, 0].set_title("Time reparameterization")
    axes[0, 1].set_title("State scaling")
    axes[0, 1].set_yticks((1.0, 1.1, 1.2, 1.3, 1.4))
    axes[1, 1].set_yticks((1.0, 1.1, 1.2))
    for axis in axes[1]:
        axis.set(xlim=(0.0, 1.0), xticks=np.linspace(0.0, 1.0, 5), xlabel=r"Transformed time $t$")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    order = (0, 1, 3, 4, 2)
    figure.legend([handles[i] for i in order], [labels[i] for i in order],
                  ncols=len(order), loc="outside upper center")
    return figure


def selection_diagnostics(data):
    ranking = read_rows(data / "gmm" / "second_truncated_ranking.csv")
    gaps = read_rows(data / "gmm" / "second_truncated_selection_gap.csv")
    figure, (inversion, selection) = plt.subplots(1, 2, figsize=(6.5, 2.45), layout="constrained")
    for method in ("LEAD", "SECOND"):
        rows = budget_grid([row for row in ranking if row["method"] == method and
                            row["ranking_protocol"] == "all_validation_scores"], "N", RANKING_BUDGETS)
        if any(row["score_split"] != "validation" or row["target_split"] != "diagnostic"
               or int(row["included_raw_pairs"]) != 4656 for row in rows):
            raise ValueError(f"Unexpected ranking evidence for {method}")
        method_curve(inversion, RANKING_BUDGETS, 100 * column(rows, "raw_reversal_rate"), method)
    for method in ("LEAD", "SECOND", "DIRECT_N"):
        rows = budget_grid([row for row in gaps if row["method"] == method], "N", RANKING_BUDGETS)
        method_curve(selection, RANKING_BUDGETS, 100 * column(rows, "relative_gap"), method)
    budget_axis(inversion, RANKING_BUDGETS)
    inversion.set(title="(a) Ranking across 97 candidates", ylabel="Raw ranking inversions (%)",
                  ylim=(0, 14.2), yticks=(0, 4, 8, 12))
    budget_axis(selection, RANKING_BUDGETS)
    selection.set_yscale("symlog", linthresh=0.01, linscale=0.3)
    selection.set(title="(b) Error of the selected candidate", ylabel="Relative MSE selection gap (%)",
                  ylim=(-0.003, 21))
    selection.set_yticks((0, 0.01, 0.1, 1, 10), ("0", "0.01", "0.1", "1", "10"))
    for axis in (inversion, selection):
        axis.legend(loc="upper right")
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "results" / "report_data")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "report_figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
        "axes.titlelocation": "left", "axes.titlepad": 5, "legend.frameon": False,
        "legend.fontsize": 7.5, "legend.labelspacing": 0.3, "legend.handlelength": 2.0,
        "pdf.fonttype": 42,
    })
    figures = (error_diagnostics, gmm_performance, ac32_results, schedule_shapes, selection_diagnostics)
    for plot in figures:
        figure = plot(args.data)
        for axis in figure.axes:
            style_axis(axis)
            axis.yaxis.set_minor_locator(NullLocator())
        path = args.output / f"{plot.__name__}.pdf"
        figure.savefig(path, metadata={"CreationDate": None})
        plt.close(figure)
        print(path)


if __name__ == "__main__":
    main()
