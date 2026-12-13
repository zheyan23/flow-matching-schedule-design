# Run the Gaussian-mixture experiments

MAIN, SYM, and HARD run on CPU in float64. Use the setup in the [README](../README.md) and run commands from the repository root.

The [schedule implementation](../src/flow_schedule/schedule.py) corresponds to Appendix B.2. The [configurations](../configs/) contain the solver settings for Table B.1. LIP uses the averaged squared Lipschitz criterion of Chen et al., and BOUND uses scalar propagation estimates motivated by Shaul et al. [Chen et al.](https://arxiv.org/abs/2509.01629v3) · [Shaul et al.](https://arxiv.org/abs/2310.19075)

## Refit and evaluate

Each model has three calibrations. Each uses 1,024 fitting and 2,048 independent validation samples, with three Powell starts capped at 200 objective calls per start. All three evaluations share 10,000 test noises and cover 4–256 velocity field evaluations (NFE) in powers of two.

| Model | Config | Run directory |
| --- | --- | --- |
| MAIN | `configs/gmm_main.yaml` | `runs/gmm_main` |
| SYM | `configs/gmm_sym.yaml` | `runs/gmm_sym` |
| HARD | `configs/gmm_hard_refined_g1.yaml` | `runs/gmm_hard` |

The defaults in these commands are for MAIN.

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

For SYM or HARD, pass the model's `--config` at every stage. Set `g1 --output` to the model's run directory plus `/prefit`. In each `run_formal` command, set `--gate` to `prefit/g1_status.json` and `--output` to `formal`, both inside the model's run directory.

### HARD reference checks

HARD's pre-fit convergence check extends to 262,144 Euler steps. Run the precision audits after generating both G1 outputs.

```sh
python -m experiments.robustness_reference --config configs/gmm_hard_refined_g1.yaml --output runs/gmm_hard/reference --g1 runs/gmm_hard/prefit --g1 runs/gmm_hard/formal/postfit_g1
python -m experiments.robustness_holdout_reference --config configs/gmm_hard_refined_g1.yaml --output runs/gmm_hard/holdout_reference
```

### MAIN ranking and SECOND

After the MAIN runs finish, set `OPENBLAS_NUM_THREADS=1` in your shell to match the archived runs. G3 builds the 97-schedule candidate library. The final command reuses SECOND's terminal vectors for the common-validation comparison in Figure B.2.

```sh
python -m experiments.run_formal g3
python -m experiments.run_second g1
python -m experiments.run_second ranking
python -m experiments.run_second benchmark
python -m experiments.second_truncated
```

A full rerun creates several GB of intermediate files under `runs/`.

## Evaluate the fitted schedules

To replay MAIN repeat 0, create `runs/gmm_main/replay/repeat_0/` and copy the [selected schedules](../results/frozen/gmm_main/repeat_0/selected_schedules.json) there. With the saved pre-fit status file, `g2-eval` verifies that the configuration and core source match the saved run.

```sh
python -m experiments.run_formal g2-eval --gate results/frozen/gmm_main/checks/prefit/g1_status.json --output runs/gmm_main/replay --repeat 0
```

For the other repeats, use their corresponding schedule file, destination subdirectory, and `--repeat`. For SYM or HARD, use the matching archived schedule and gate from [results/frozen](../results/frozen/), pass the model's `--config`, and choose a separate `--output`.
