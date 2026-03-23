# Ensemble Uncertainty Notes

## Scope

Neon now includes deep-ensemble predictive uncertainty for the slab-family surrogate workflows.

This is:

- ensemble disagreement across independently seeded models
- per-target predictive mean plus predictive standard deviation

This is not:

- a Bayesian posterior
- a calibrated guarantee of epistemic uncertainty

## Current implementation

The shipped standalone ensemble workflows use 5 members.

Supported model families:

- Model A baseline surrogate
- Model B hybrid surrogate
- Model C enhanced hybrid surrogate

The main scripts are:

```bash
.venv/bin/python examples/ai/scripts/train_ensemble.py --config examples/ai/configs/slab_surrogate_ensemble.json
.venv/bin/python examples/ai/scripts/evaluate_ensemble.py --config examples/ai/configs/slab_surrogate_ensemble_eval.json
.venv/bin/python examples/ai/scripts/train_ensemble.py --config examples/ai/configs/slab_hybrid_benchmark_ensemble.json
.venv/bin/python examples/ai/scripts/evaluate_ensemble.py --config examples/ai/configs/slab_hybrid_benchmark_ensemble_eval.json
.venv/bin/python examples/ai/scripts/train_ensemble.py --config examples/ai/configs/slab_hybrid_enhanced_ensemble.json
.venv/bin/python examples/ai/scripts/evaluate_ensemble.py --config examples/ai/configs/slab_hybrid_enhanced_ensemble_eval.json
```

## Current benchmark-facing results

### Model A baseline ensemble

From `output/ai/slab_surrogate_ensemble_eval/ensemble_evaluation_summary.json`:

- test mean MAE: `0.1123`
- OOD mean MAE: `0.1172`
- overall mean predictive std:
  - test `0.0086`
  - OOD `0.0212`
- overall uncertainty-error correlation:
  - test `-0.0087`
  - OOD `-0.0920`

### Model C enhanced hybrid ensemble

From `output/ai/slab_hybrid_enhanced_ensemble_eval/ensemble_evaluation_summary.json`:

- test mean MAE: `0.1155`
- OOD mean MAE: `0.1293`
- overall mean predictive std:
  - test `0.0129`
  - OOD `0.0258`
- overall uncertainty-error correlation:
  - test `-0.2913`
  - OOD `0.2458`

## Interpretation

The supported claim is limited but useful:

- average predictive spread increases on the shipped OOD probe for both Model A and Model C

The unsupported claims are equally important:

- Model A ensemble spread is not a reliable sample-level error ranker in the shipped test or OOD sets
- Model C ensemble spread is only modestly informative on the shipped OOD probe and is anti-correlated with error on the shipped test split
- no calibration claim is justified from the current diagnostics

## Outputs

Each ensemble evaluation writes:

- aggregate predictions
- per-member predictions
- scalar metrics
- uncertainty summaries
- uncertainty-vs-error plots

Hybrid ensembles also write:

- field metrics
- residual statistics
- boundary statistics
- source statistics

## Recommended use

- use predictive spread as a screening heuristic
- expect higher spread off-domain on average
- do not replace direct solver reevaluation with ensemble uncertainty alone
