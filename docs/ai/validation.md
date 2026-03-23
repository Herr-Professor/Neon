# AI Validation Notes

## Scope

Neon now has three connected learned-model paths:

- a data-driven slab-family scalar surrogate
- a hybrid slab-family surrogate with centerline field supervision plus reduced residual, boundary-aware, and source-aware terms
- an ensemble and active-learning layer built on top of those surrogate families

The direct Neon solver remains the reference model for all of them.

## What is being checked

Common checks:

- deterministic dataset generation from explicit JSON configs
- benchmark-facing slab target generation alongside the legacy proxy targets
- held-out split metrics on solver-generated data
- parity plots and prediction tables for manual inspection
- explicit out-of-domain flagging from recorded feature bounds
- direct Neon reevaluation of top inverse-design candidates
- ensemble member prediction tables and predictive spread summaries
- uncertainty-vs-error plots
- design-level active-learning acquisition logs with direct solver reruns for acquired labels

Hybrid-specific checks:

- reduced centerline dataset preparation from stored direct Neon outputs
- finite residual statistics from the reduced discrete Helmholtz operator
- training histories that log scalar, field, residual, boundary, and source terms separately
- physics-weight sensitivity sweeps
- train-size and physics-weight ablations against the data-driven baseline
- direct comparison between the data-driven baseline and the hybrid model on held-out data
- passive-vs-active acquisition comparisons for Models A, B, and C on matched budgets

## What is not being claimed

- no claim of general Maxwell-level predictive capability
- no claim of reliable extrapolation outside the recorded training domain
- no claim that the hybrid model enforces the full 2D Helmholtz equation everywhere
- no claim that the learned models replace direct simulation
- no claim that inverse-design rankings are meaningful without direct Neon rechecks
- no claim that ensemble spread is a calibrated posterior uncertainty
- no claim that the current reduced-budget active-learning result settles the question beyond this slab benchmark

## Current interpretation of the current AI milestone

The current learned stack should be viewed as a benchmark platform rather than a mature predictive product.

On the current slab benchmark:

- the new benchmark-facing slab normalization materially improves TMM agreement for the normal-incidence scalar slab family
- the ensemble workflows produce per-sample predictive spread for both in-domain and OOD evaluation
- ensemble spread rises on the shipped OOD probe, but uncertainty-error correlation remains mixed
- the reduced-budget active-learning comparison gives small in-domain gains for all three model families once the labeling budget rises from 4 to 6 train designs
- that same reduced-budget comparison does not improve the shipped OOD probe for any of Models A, B, or C

That keeps the current claims narrow:

- implemented and testable
- benchmark-specific and evidence-based
- not uniformly better in every regime

## Current success criteria

For the present AI milestone, the workflows are considered to be working as intended when:

1. the dataset generation scripts reproduce the same structure for a fixed seed
2. training produces a checkpoint and finite losses
3. evaluation produces finite held-out metrics and explicit OOD warnings when appropriate
4. the hybrid workflow reports finite residual statistics and separate loss components
5. inverse-design workflows produce candidate rankings and direct Neon reevaluation tables
6. ensemble evaluation writes finite predictive spread and member prediction tables
7. active-learning acquisition reruns are generated with the direct solver rather than surrogate labels

These are workflow-level checks, not proof of broad predictive reliability.

## What would indicate a likely bug

- inconsistent dataset row counts for a fixed config and seed
- missing or non-finite training losses
- checkpoint inference failing on held-out data
- OOD probe samples being treated as in-domain when features fall outside the stored bounds
- non-finite hybrid residual statistics
- physics-weight changes producing obviously broken training behavior
- inverse-design reevaluation failing to launch direct solver cases
- active-learning acquisition logs containing designs that were not directly rerun
- ensemble summaries missing member-level outputs or predictive spread columns

## Recommended user checks

Before using a trained model in a study:

1. inspect `dataset_metadata.json` and confirm the parameter domain matches the intended use
2. inspect `training_summary.json` and `history.csv` together
3. inspect parity plots and prediction tables, not just summary metrics
4. inspect hybrid residual tables and residual plots if you are using the hybrid model
5. generate a small OOD probe if you expect to move near or beyond the domain edges
6. directly rerun any candidate design you intend to report
7. inspect uncertainty-vs-error plots before trusting ensemble spread as a ranking signal
8. keep passive and active labeling budgets matched when judging active-learning gains

## Known gaps

- no calibrated uncertainty guarantee
- no full 2D field prediction model yet
- no full 2D Helmholtz residual loss yet
- no broad multi-seed active-learning study shipped yet
- no evidence yet that active learning improves the current OOD probe
- no general rigorous flux normalization beyond the current slab benchmark-facing scalar normalization

More detail for the hybrid workflow is in [hybrid/validation.md](hybrid/validation.md).
