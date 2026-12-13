# Directional Error Propagation for Schedule Design in Flow Matching

ESE 6180 final project · Zheyan Li · University of Pennsylvania

We fit time reparameterizations and state scalings for a fixed flow-matching model to reduce forward Euler error at the same number of velocity field evaluations (NFE). Each Euler endpoint is compared with a reference solve from the same initial noise.

LEAD propagates local Euler errors to estimate the leading endpoint error. The Gaussian-mixture (GMM) runs compare LEAD with the identity schedule, LIP, BOUND, and DIRECT, which fits the finite-step error at each budget. They also test time-only LEAD, reuse of the 16-step DIRECT schedule, and SECOND on a fixed set of MAIN schedules. The Allen–Cahn (AC32) run compares LEAD and DIRECT on a shared candidate set for a pretrained model with fixed weights.

[Final report](report/Directional_Schedule_Design.pdf)

## Setup

Use Python 3.11 or later. From the repository root, set up a virtual environment in Bash.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, replace the activation line with `./.venv/Scripts/Activate.ps1`. If activation is restricted, use `./.venv/Scripts/python.exe` for the remaining Python commands.

The published runs used Python 3.13.11. The [run manifests](results/frozen/) record exact library versions and RNG stream tuples. The analytic experiments run on CPU in float64.

## Reproduce the report figures and tables

```sh
python -m experiments.plot_report
python -m experiments.report_tables
```

The first command redraws five figure PDFs in `runs/report_figures/`. The second exports Tables B.2–B.4 to `runs/report_tables/` as CSV. Both read the [archived results](results/README.md) without rerunning the experiments or downloading the AC32 checkpoint. Table B.1 describes the settings in `configs/`. Run the unit tests with `python -m pytest -q`.

## Rerun the GMM experiments

Run these stages for MAIN, SYM, and HARD. Use each model's config for every stage and keep its own output directory.

| Model | Config | Output directory |
| --- | --- | --- |
| MAIN | `configs/gmm_main.yaml` | `runs/gmm_main` |
| SYM | `configs/gmm_sym.yaml` | `runs/gmm_sym` |
| HARD | `configs/gmm_hard_refined_g1.yaml` | `runs/gmm_hard` |

These commands run MAIN using the default config and directories.

```sh
python -m experiments.run_gmm g1 --output runs/gmm_main/prefit
python -m experiments.run_formal g2-fit --repeat 0
python -m experiments.run_formal g2-fit --repeat 1
python -m experiments.run_formal g2-fit --repeat 2
python -m experiments.run_formal postfit-g1
python -m experiments.run_formal g2-eval --repeat 0
python -m experiments.run_formal g2-eval --repeat 1
python -m experiments.run_formal g2-eval --repeat 2
python -m experiments.run_formal g2-report
```

For SYM or HARD, pass its `--config` to every command. Set `--output` to `runs/gmm_sym/prefit` or `runs/gmm_hard/prefit` for `g1`. For each `run_formal` command, set `--gate` to that pre-fit directory's `g1_status.json` and `--output` to the model's `formal` directory.

All three evaluations for a model share 10,000 test noises and cover 4–256 NFE in powers of two. HARD's pre-fit check extends through 262,144 Euler steps. Its reference precision audits use the generated pre-fit and post-fit directories.

```sh
python -m experiments.robustness_reference --config configs/gmm_hard_refined_g1.yaml --output runs/gmm_hard/reference --g1 runs/gmm_hard/prefit --g1 runs/gmm_hard/formal/postfit_g1
python -m experiments.robustness_holdout_reference --config configs/gmm_hard_refined_g1.yaml --output runs/gmm_hard/holdout_reference
```

After the MAIN runs finish, set `OPENBLAS_NUM_THREADS=1` to match the archived runs. These commands build the fixed 97-schedule library, run SECOND, and reuse the terminal vectors from `ranking` for the common-validation comparison in Figure B.2.

```sh
python -m experiments.run_formal g3
python -m experiments.run_second g1
python -m experiments.run_second ranking
python -m experiments.run_second benchmark
python -m experiments.second_truncated
```

A fresh full run creates several GB of intermediate caches under `runs/`.

To replay the paired test with published schedules, copy `results/frozen/gmm_main/repeat_0/selected_schedules.json` to `runs/gmm_main/replay/repeat_0/` and use the archived G1 receipt. Change the repeat index for the other two calibrations.

```sh
python -m experiments.run_formal g2-eval --gate results/frozen/gmm_main/checks/prefit/g1_status.json --output runs/gmm_main/replay --repeat 0
```

## Rerun AC32

Install the optional dependencies with `python -m pip install -r requirements-ac32.txt`. Obtain the exact external U-Net and Zenodo checkpoint using the [AC32 setup instructions](docs/AC32.md). The shipped config uses the report's 17 candidates, 16/32/128 calibration/validation/test noises, and 8, 16, 32, and 64 NFE.

```sh
python -m experiments.run_ac32 probe --config configs/ac32.yaml --output runs/ac32/probe
python -m experiments.run_ac32 compare --config configs/ac32.yaml --gate runs/ac32/probe --output runs/ac32/compare
```

The reported comparison used a two-thread CPU and took about 21 minutes after the probe. Endpoint errors average squared deviations over the 32 spatial coordinates.

## Repository layout

- `src/flow_schedule/` contains the schedule family, velocity fields, integrators, and objectives.
- `configs/` contains the frozen experiment parameters and seed definitions.
- `experiments/` contains the run stages and report plotting and table scripts.
- `results/` contains the published numbers, schedules, and run records. See the [data index](results/README.md).
- `tests/` contains the numerical and protocol checks.
