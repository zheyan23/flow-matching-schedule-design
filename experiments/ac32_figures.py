"""Plot the paired Allen–Cahn endpoint evaluation."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.plot_style import METHOD_COLORS


METHODS = ("ORIGINAL", "LEAD", "DIRECT_N", "DIRECT16_TRANSFER")
PROFILE_NFE = 32


def _save(figure, output, name):
    for extension in ("pdf", "png"):
        figure.savefig(output / f"{name}.{extension}", dpi=180)
    plt.close(figure)


def plot_figures(
    output: Path,
    rows: list[dict],
    test_reference: np.ndarray,
    endpoints: dict[tuple[str, int], np.ndarray],
    dataset: np.ndarray | None = None,
):
    """Save figures from archived test endpoints and an optional reference dataset."""
    output.mkdir(parents=True, exist_ok=True)
    budgets = sorted({row["nfe"] for row in rows})
    figure, axis = plt.subplots(figsize=(6.4, 3.7), layout="constrained")
    for method in METHODS:
        scores = {row["nfe"]: row["rmse"] for row in rows if row["method"] == method}
        if scores:
            axis.plot(budgets, [scores.get(nfe) for nfe in budgets], "o-",
                      color=METHOD_COLORS[method], label=method, markersize=4)
    axis.set_xscale("log", base=2)
    axis.set(yscale="log", xlabel="Online NFE", ylabel="Paired RMSE (spatial mean)",
             title="Allen–Cahn · 32-point grid")
    axis.set_xticks(budgets, [str(nfe) for nfe in budgets])
    axis.grid(alpha=0.22)
    axis.legend()
    _save(figure, output, "ac32_rmse_nfe")

    reference = test_reference[:3]
    grid = np.arange(test_reference.shape[-1])
    figure, axes = plt.subplots(2, len(reference), figsize=(9.2, 4.6),
                                squeeze=False, sharex=True, sharey="row", layout="constrained")
    for index, (profile, error) in enumerate(axes.T):
        profile.plot(grid, reference[index], color="black", linestyle="--", label="ODE reference")
        error.axhline(0, color="0.82", linewidth=0.8)
        for method in ("ORIGINAL", "LEAD"):
            endpoint = endpoints[method, PROFILE_NFE][index]
            profile.plot(grid, endpoint, color=METHOD_COLORS[method], label=method)
            error.plot(grid, endpoint - reference[index], color=METHOD_COLORS[method])
        profile.set_title(f"Test noise {index + 1}")
        error.set_xlabel("Grid index")
    axes[0, 0].set_ylabel("Field value")
    axes[1, 0].set_ylabel("Signed error")
    axes[0, 0].legend(fontsize=8)
    figure.suptitle(f"Allen–Cahn test profiles · {PROFILE_NFE} NFE")
    _save(figure, output, "ac32_test_profiles_n32")

    if dataset is not None:
        fields = [
            ("Reference dataset", dataset, "0.45", "--"),
            ("ODE reference", test_reference, "black", "-"),
            *[(method, endpoints[method, PROFILE_NFE], METHOD_COLORS[method], "-")
              for method in ("ORIGINAL", "LEAD", "DIRECT_N")],
        ]
        means = []
        for label, values, color, style in fields:
            spatial_means = values.mean(axis=-1).reshape(-1)
            finite = spatial_means[np.isfinite(spatial_means)]
            if finite.size < spatial_means.size:
                label += f" ({finite.size}/{spatial_means.size} finite)"
            means.append((label, finite, color, style))
        bins = np.histogram_bin_edges(np.concatenate([values for _, values, _, _ in means]), bins=40)
        figure, axis = plt.subplots(figsize=(6.4, 3.7), layout="constrained")
        for label, values, color, style in means:
            if values.size:
                axis.hist(values, bins=bins, density=True, histtype="step", linewidth=1.5,
                          color=color, linestyle=style, label=label)
        axis.set(xlabel="Spatial mean of field", ylabel="Density",
                 title=f"Allen–Cahn spatial means · {PROFILE_NFE} NFE")
        axis.grid(alpha=0.22)
        axis.legend(fontsize=8)
        _save(figure, output, "ac32_spatial_means_n32")
