# Hybrid Validation Notes

## Validation target

The hybrid workflow is still being checked as a reduced Helmholtz-informed slab surrogate. The direct Neon solver remains the reference path.

The current validation target is not:

- full-domain PDE fidelity
- generalization to arbitrary geometries
- broad OOD trustworthiness

It is:

- whether the reduced hybrid workflow is implemented correctly
- whether the added physics terms measurably change the benchmark
- whether Model C improves on Model B in a scientifically honest A/B/C comparison
- whether the new uncertainty and active-learning layers add useful benchmark diagnostics without overclaiming

## What is currently checked

### 1. Dataset and operator preparation

- centerline crops load correctly from direct Neon outputs
- residual masks are finite and non-empty
- background, source-side, and transmission-side masks are present
- linked grid, source, and absorber metadata are written into `dataset_metadata.json`
- reference residual statistics are finite

### 2. Loss execution

- residual loss executes on predicted centerline fields
- boundary-aware loss executes on transmitted-side boundary windows
- source-aware loss executes on source-side background windows
- the new terms are independently switchable by config

### 3. Training and inference

- training logs separate scalar, field, residual, boundary, and source terms
- checkpoint reload works for both Model B and Model C
- evaluation writes scalar metrics, field metrics, residual statistics, boundary statistics, and source statistics

### 4. Baseline vs current hybrid vs enhanced hybrid

- Model A, Model B, and Model C are compared on the same slab family
- full-data test and OOD metrics are written to `full_model_comparison.csv`
- reduced-data comparisons are written to `reduced_data_summary.csv`
- reduced-budget passive-vs-active comparisons are written under `output/ai/slab_passive_vs_active_abc`

### 5. Component ablations and weight sensitivity

- Model C with boundary loss removed
- Model C with source loss removed
- boundary-loss weight sweep
- source-loss weight sweep

### 6. Inverse-design reevaluation

- top candidates from baseline, Model B, and Model C screening are rerun with the direct solver
- the directly reevaluated best candidates are summarized in `output/ai/slab_inverse_design_comparison/best_candidate_comparison.csv`

### 7. Ensemble uncertainty and active learning

- deep ensembles run for the benchmark-facing target set
- predictive spread is recorded for each sample and target
- passive and uncertainty-guided acquisition are compared at matched labeling budgets
- acquired designs are rerun with the direct solver and not pseudo-labeled

## Current benchmark results

### Full-data A/B/C comparison

From `output/ai/slab_hybrid_enhanced_study/study_summary.json`:

- Model A:
  - test mean MAE `0.1548`
  - OOD mean MAE `0.2627`
- Model B:
  - test mean MAE `0.1616`
  - OOD mean MAE `0.2802`
- Model C:
  - test mean MAE `0.1522`
  - OOD mean MAE `0.2653`

So Model C improves on Model B in both regimes, but it still does not beat Model A on the shipped OOD probe.

### Full-data component ablation

From `output/ai/slab_hybrid_enhanced_study/study_summary.json`:

- removing the source-aware term worsens test mean MAE by about `+0.0103`
- removing the boundary-aware term changes test mean MAE by about `-0.0001`
- removing the source-aware term also worsens OOD mean MAE
- removing the boundary-aware term has a negligible full-data OOD effect in the current sweep

That is the main current component-level finding:

- source-aware loss matters
- boundary-aware loss is active but weak on this benchmark at the shipped full-data setting

### Reduced-data study

From `output/ai/slab_hybrid_enhanced_study/study_summary.json`:

- Model C beats Model B on test in `4/6` train-size settings
- Model C beats Model A on test in `5/6` train-size settings
- Model C beats Model B on OOD in `5/6` train-size settings
- Model C beats Model A on OOD in `0/6` train-size settings

This supports a careful claim that Model C is better than the current hybrid model, especially in reduced-data settings, but not a claim that it is now the best model overall.

### Loss-weight sensitivity

From `output/ai/slab_hybrid_enhanced_study/weight_sensitivity.csv`:

- best boundary weight in the current sweep:
  - `0.005`
  - test mean MAE `0.1520`
- best source weight in the current sweep:
  - `0.05`
  - test mean MAE `0.1522`

Larger weights did not help automatically.

### Benchmark-facing target set and TMM interpretation

The hybrid benchmark-facing configs now use:

- `benchmark_normalized_transmission`
- `benchmark_normalized_reflection`
- `normalized_peak_intensity`

The reason is not cosmetic. The benchmark-facing slab normalization materially improves the current scalar slab comparison to TMM:

- legacy proxy normalization:
  - mean `|delta_T| = 0.2279`
  - mean `|delta_R| = 0.0662`
- benchmark-facing normalization:
  - mean `|delta_T| = 0.0489`
  - mean `|delta_R| = 0.0489`

This is still benchmark-specific scalar normalization, not a general flux normalization claim.

### Ensemble uncertainty

From `output/ai/slab_hybrid_enhanced_ensemble_eval/ensemble_evaluation_summary.json`:

- Model C test mean MAE: `0.1155`
- Model C OOD mean MAE: `0.1293`
- Model C overall mean predictive std:
  - test `0.0129`
  - OOD `0.0258`
- Model C overall uncertainty-error correlation:
  - test `-0.2913`
  - OOD `0.2458`

So the ensemble does register larger spread off-domain on average, but its sample-level ranking quality is mixed.

### Passive vs active on the reduced-budget study

The shipped comparison is intentionally modest:

- one seed
- 4 initial labeled train designs
- one acquisition round of 2 more designs
- 3-member ensembles inside the active-learning loop

From the per-run summaries under `output/ai/slab_passive_vs_active_abc`:

| Model | Budget | Passive Test MAE | Active Test MAE | Passive OOD MAE | Active OOD MAE |
| ----- | ------ | ---------------- | --------------- | --------------- | -------------- |
| Model A | 4 | 0.1329 | 0.1329 | 0.1289 | 0.1289 |
| Model A | 6 | 0.1330 | 0.1273 | 0.1249 | 0.1320 |
| Model B | 4 | 0.1370 | 0.1370 | 0.1305 | 0.1305 |
| Model B | 6 | 0.1374 | 0.1300 | 0.1293 | 0.1440 |
| Model C | 4 | 0.1367 | 0.1367 | 0.1267 | 0.1267 |
| Model C | 6 | 0.1388 | 0.1308 | 0.1300 | 0.1362 |

The supported interpretation is narrow:

- uncertainty-guided acquisition improved held-out test MAE for Models A, B, and C once the budget rose to 6 labeled designs
- none of the three models improved the shipped OOD probe under the same reduced-budget study
- the Model C test gain over Model B was only about `0.0003` larger on the averaged active-vs-passive gain metric, so the current physics-interaction signal is effectively neutral

## What currently counts as success

For the current milestone, the hybrid validation is successful if:

1. the new masks and metadata are written correctly
2. all loss components remain finite during training
3. Model C runs end to end with reproducible outputs
4. the ablations show that the new loss terms have measurable numerical effect
5. the direct solver remains the final arbiter for inverse-design candidates
6. ensemble evaluation writes finite predictive spread and member outputs
7. active-learning acquisitions are direct solver reruns rather than pseudo-labels

## What would indicate a likely bug

- missing source or absorber metadata in the hybrid dataset
- empty source-side or transmission-side masks
- non-finite boundary/source statistics
- changing boundary or source weights producing literally no change across repeated runs
- checkpoint reload failing for Model C
- inverse-design reevaluation failing to launch direct Neon runs
- active-learning acquisitions using designs outside the train-design pool
- missing predictive-std columns in hybrid ensemble outputs

## Important interpretation limits

The new Model C result is still limited.

- the field target is still only a centerline crop
- the residual is still only a 1D reduced residual
- the boundary-aware term is still a local proxy based on the scalar post-processing decomposition
- the source-aware term does not include the actual source plane because the crop begins to the right of it
- the OOD probe still favors the simpler baseline overall
- the active-learning gains currently appear only on the held-out test split, not on the shipped OOD probe

So the current result supports:

- improved reduced hybrid formulation for this slab benchmark
- functioning benchmark-facing uncertainty and active-learning workflows for the reduced hybrid model

not:

- broad hybrid superiority
- robust OOD generalization
- full-domain physics enforcement
- proven active-learning advantage on the current OOD probe

## Recommended user checks

Before using the enhanced hybrid outputs in a study:

1. inspect `training_summary.json` and confirm the boundary/source weights match the intended run
2. inspect `metrics_test.json` and `metrics_ood_probe.json`, not only the parity plots
3. inspect `physics_statistics_*.csv` or `residual_statistics_*.csv`
4. compare Model C against both Model A and Model B
5. inspect uncertainty-vs-error plots before using ensemble spread as a ranking signal
6. rerun any inverse-design candidate with the direct solver

The main artifacts for the current repository state are:

- `output/ai/slab_hybrid_enhanced_eval/metrics_test.json`
- `output/ai/slab_hybrid_enhanced_eval/metrics_ood_probe.json`
- `output/ai/slab_hybrid_enhanced_study/full_model_comparison.csv`
- `output/ai/slab_hybrid_enhanced_study/weight_sensitivity.csv`
- `output/ai/slab_hybrid_enhanced_study/reduced_data_summary.csv`
- `output/ai/slab_hybrid_enhanced_study/study_summary.json`
- `output/ai/slab_hybrid_enhanced_ensemble_eval/ensemble_evaluation_summary.json`
- `output/ai/slab_passive_vs_active_abc/model_b/random/seed_07/active_learning_summary.json`
- `output/ai/slab_passive_vs_active_abc/model_b/uncertainty/seed_07/active_learning_summary.json`
- `output/ai/slab_passive_vs_active_abc/model_c/random/seed_07/active_learning_summary.json`
- `output/ai/slab_active_learning_model_c/active_learning_summary.json`

## Failure modes to watch

- lower residuals without better scalar metrics
- apparent OOD gains over Model B that still fail to beat Model A
- inverse-design rankings that change after direct reevaluation
- sensitivity to crop placement, source index, or boundary-region width
- active-learning gains disappearing once the budget or seed changes
