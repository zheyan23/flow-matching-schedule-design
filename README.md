# Directional Error Propagation for Schedule Design in Flow Matching

ESE 6180 final project · Zheyan Li · University of Pennsylvania

We study whether changing time and scale along a fixed flow can make forward Euler more accurate at the same number of velocity field evaluations (NFE). We compare each Euler endpoint with a reference from the same initial noise.

LEAD chooses a schedule using the leading term of the global Euler error expansion. On three Gaussian mixtures, we compare it with the identity schedule, LIP, BOUND, and direct finite-step fitting. On MAIN, we also test a second-order correction. The AC32 experiment uses a pretrained Allen–Cahn model and reports spatially averaged endpoint RMSE.

[Final report](report/Directional_Schedule_Design.pdf)

## Setup

The package requires Python 3.11 or later. Offline installation and tests were verified with Python 3.13.11. From the repository root, run these commands in Bash.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `./.venv/Scripts/Activate.ps1` to activate. If activation is restricted, use `./.venv/Scripts/python.exe` for the remaining Python commands.

## Reproduce the report from saved results

```sh
python -m experiments.plot_report
python -m experiments.report_tables
```

The commands redraw the five figures as PDFs in `runs/report_figures/` and export Tables B.2–B.4 as CSVs in `runs/report_tables/`. Both use the [saved results](results/README.md) and run without model weights. Table B.1 describes the solver settings in [configs](configs/). To run the unit tests, use `python -m pytest -q`.

## Rerun the experiments

- [Gaussian mixtures](docs/GMM.md) covers MAIN, SYM, and HARD, the MAIN ranking and SECOND experiments, and how to evaluate the fitted schedules.
- [Allen–Cahn model](docs/AC32.md) covers the pinned U-Net, Zenodo checkpoint, license, and the two-stage CPU run.

The [run manifests](results/frozen/) record the Python version, package versions, and random stream seeds for the reported runs.

## Repository layout

| Path | Contents |
| --- | --- |
| [`src/flow_schedule/`](src/flow_schedule/) | Schedules, velocity fields, integrators, and objectives |
| [`configs/`](configs/) | Experiment settings and seed definitions |
| [`experiments/`](experiments/) | Run commands and report generation |
| [`results/`](results/README.md) | Reported results, fitted parameters, and run records |
| [`tests/`](tests/) | Numerical and protocol checks |
