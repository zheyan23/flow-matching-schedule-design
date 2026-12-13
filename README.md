# Directional Error Propagation for Schedule Design in Flow Matching

ESE 6180 final project · Zheyan Li · University of Pennsylvania

This project asks how to choose a time reparameterization and state scaling for a fixed flow-matching model so that forward Euler is more accurate at the same number of velocity evaluations. The metric is the endpoint error relative to a reference solve from the same initial noise.

LEAD fits the leading Euler error coefficient by propagating local defects along each trajectory. The GMM experiments compare it with the identity schedule, LIP, BOUND, and DIRECT, which fits the finite-step error at each budget. They also evaluate a time-only LEAD fit, transfer of the DIRECT schedule fitted at 16 steps, and SECOND, which uses the next term in the error expansion to rank a fixed set of MAIN schedules. The Allen–Cahn (AC32) experiment compares LEAD and DIRECT on a shared candidate set for a frozen pretrained model.

[Final report](report/Directional_Schedule_Design.pdf)

## Setup

Use Python 3.11 or later. Run the commands from the repository root.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `./.venv/Scripts/Activate.ps1` in place of the `source` line. The published runs used Python 3.13.11. The preserved [run manifests](results/frozen/) record exact library versions and RNG stream tuples. The analytic experiments run on CPU in float64. See [AC32 setup](docs/AC32.md) for PyTorch and the upstream model.

## Reproduce the report figures and tables

```sh
python -m experiments.plot_report
python -m experiments.report_tables
python -m pytest -q
```

The first command regenerates the five figure PDFs in `runs/report_figures/`. The second exports the numerical appendix tables B.2–B.4 as CSV in `runs/report_tables/`. Table B.1 describes the settings in `configs/`. The plotting and table commands read the published data in [results/report_data](results/report_data/) and require neither expensive ODE solves nor the AC32 checkpoint.

## Rerun the GMM experiments

Run these stages for MAIN, SYM, and HARD. Use each model's config for every stage and keep its own output directory.

| Model | Config | Output directory |
| --- | --- | --- |
| MAIN | `configs/gmm_main.yaml` | `runs/gmm_main` |
| SYM | `configs/gmm_sym.yaml` | `runs/gmm_sym` |
| HARD | `configs/gmm_hard_refined_g1.yaml` | `runs/gmm_hard` |

The commands below show MAIN. Run both repeat-indexed commands sequentially for each of `0`, `1`, and `2`. The repeated evaluations share the same 10,000 test noises and cover 4–256 NFE in powers of two. HARD's pre-fit convergence check also runs through 262,144 steps on the same diagnostic noises.

```sh
python -m experiments.run_gmm g1 --config configs/gmm_main.yaml --output runs/gmm_main/prefit
python -m experiments.run_formal g2-fit --config configs/gmm_main.yaml --gate runs/gmm_main/prefit/g1_status.json --output runs/gmm_main/formal --repeat 0
python -m experiments.run_formal g2-eval --config configs/gmm_main.yaml --gate runs/gmm_main/prefit/g1_status.json --output runs/gmm_main/formal --repeat 0
python -m experiments.run_formal postfit-g1 --config configs/gmm_main.yaml --gate runs/gmm_main/prefit/g1_status.json --output runs/gmm_main/formal
python -m experiments.run_formal g2-report --config configs/gmm_main.yaml --gate runs/gmm_main/prefit/g1_status.json --output runs/gmm_main/formal
```

Run `postfit-g1` after fitting repeat 0, and `g2-report` after evaluating all three repeats. The HARD reference precision audits use the generated pre-fit and post-fit directories.

```sh
python -m experiments.robustness_reference --config configs/gmm_hard_refined_g1.yaml --output runs/gmm_hard/reference --g1 runs/gmm_hard/prefit --g1 runs/gmm_hard/formal/postfit_g1
python -m experiments.robustness_holdout_reference --config configs/gmm_hard_refined_g1.yaml --output runs/gmm_hard/holdout_reference
```

After the MAIN runs finish, set `OPENBLAS_NUM_THREADS=1` to match the archived runs and build the fixed 97-schedule library. The last command reuses the terminal vectors saved by `ranking` and reproduces the common-validation comparison used by Figure B.2.

```sh
python -m experiments.run_formal g3
python -m experiments.run_second g1
python -m experiments.run_second ranking
python -m experiments.run_second benchmark
python -m experiments.second_truncated
```

A fresh full run creates several GB of intermediate caches under `runs/`. To rerun the paired GMM test alone, copy the model's three `repeat_*/selected_schedules.json` files from `results/frozen/` into the corresponding repeat subdirectories in the new formal output directory. Then run the pre-fit G1 gate and the three `g2-eval` stages, which save the per-repeat metrics.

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
