# Archived results

The figure and table scripts read the final report's archived results in `report_data/`. New runs write to `runs/`.

| Report output | Experiment stage | Data used |
| --- | --- | --- |
| Figure 1, error diagnostics | GMM `g1`, `postfit-g1`, and SECOND `g1` | [GMM convergence](report_data/gmm/g1_convergence.csv), [SECOND convergence](report_data/gmm/second_g1_convergence.csv) |
| Figure 2, GMM performance | `g2-eval` and `g2-report` | [GMM summary](report_data/gmm/g2_summary.csv) |
| Figure 3, AC32 performance and calibration | AC32 `compare` | [AC32 summary](report_data/ac32/summary.csv), [calibration objectives](report_data/ac32/calibration_objectives.csv) |
| Figure B.1, schedule shapes | MAIN `g2-fit` and AC32 `compare` | [MAIN repeat 0 schedules](report_data/gmm/main_repeat_0_schedules.csv), [AC32 selections](report_data/ac32/selection.json) |
| Figure B.2, ranking and selection | MAIN `g3`, SECOND `ranking`, then `second_truncated` | [Common-validation ranking](report_data/gmm/second_truncated_ranking.csv), [selection gaps](report_data/gmm/second_truncated_selection_gap.csv) |
| Table B.2, convergence windows | GMM `g1` and `postfit-g1` | [Convergence windows](report_data/gmm/g1_selection_and_resolution.csv) |
| Table B.3, AC32 schedules | AC32 `compare` | [AC32 candidates](report_data/ac32/candidates.json), [selections](report_data/ac32/selection.json) |
| Table B.4, offline runtime | `g2-report` | [GMM timing summary](report_data/gmm/g2_calibration_reuse_costs.csv) |

The HARD reference checks cover coordinate probes and reference precision. [Run commands](../docs/GMM.md#hard-reference-checks) · [Coordinate probes](report_data/gmm/quantile_coordinate_probes.csv) · [Reference precision](report_data/gmm/g2_reference_precision.csv)

MAIN's `g3` stage builds the candidate library and measures bound looseness. SECOND's `benchmark` stage measures auxiliary integration cost. [Bound looseness](report_data/gmm/g3_bound_looseness.csv) · [Auxiliary timing](report_data/gmm/matched_aux_summary.csv)

`frozen/` holds full-precision selections, starting points, seed tuples, the MAIN library, run manifests, and per-start optimizer traces. The AC32 NPZ contains per-sample endpoints, errors, and scores. Full reruns rebuild the larger reference, trajectory, bootstrap, and integration caches. [Run artifacts](frozen/)

### Table B.4 timing

The `DIRECT_N` “With checks” values retain 0.014–0.017 s of shared calibration reference construction per repeat. The report text describes both methods' totals as excluding it. Removing that cost would change the displayed SYM upper endpoint from 27.8 s to 27.7 s. [Per-stage costs](report_data/gmm/g2_costs.csv)
