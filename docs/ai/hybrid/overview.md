# Hybrid AI + PDE Overview

## Current formulation

Neon’s hybrid slab workflow is still a reduced field-learning problem rather than a full-domain PINN or neural operator.

- inputs:
  - slab thickness
  - slab relative permittivity real part
  - wavelength
- supervised scalar outputs:
  - benchmark-facing configs:
    - `benchmark_normalized_transmission`
    - `benchmark_normalized_reflection`
    - `normalized_peak_intensity`
  - legacy configs retain:
    - `normalized_transmission`
    - `normalized_reflection`
    - `normalized_peak_intensity`
- supervised field output:
  - a cropped complex centerline field taken from the direct Neon slab simulation

The current benchmark compares three models:

- Model A:
  - data-driven tabular MLP baseline
- Model B:
  - scalar + centerline + reduced residual
- Model C:
  - scalar + centerline + reduced residual + boundary-aware loss + source-aware loss

## What is physics-informed here

The hybrid model is physics-informed in a limited but real sense.

### Reduced residual term

Neon reconstructs the reduced scalar Helmholtz operator along the centerline:

\[
\frac{d^2 E}{dx^2} + k_0^2 \varepsilon(x) E = 0
\]

away from excluded crop-edge and interface-adjacent points.

This is implemented through:

- `ai/operators/helmholtz_1d.py`
- `ai/physics_losses/helmholtz.py`
- `ai/hybrid/workflow.py`

### Boundary-aware term

The boundary-aware term is derived from the same local forward/backward decomposition already used in the C++ post-processing path.

For the slab benchmark:

- Neon identifies a transmitted-side background window near the cropped right boundary
- that window sits just inside the current scalar PML entrance region for the slab setup
- the loss penalizes backward-wave energy fraction there

This is meant to favor outgoing-wave behavior in the absorber-adjacent region for the current reduced slab geometry.

### Source-aware term

The source-aware term is derived from the known line-source geometry in the current slab benchmark.

For the slab benchmark:

- Neon stores the source-line x-position from the linked base case
- it identifies the source-side background window between the source and the slab
- it fits a forward plane-wave template in that region
- it penalizes mismatch to that source-driven forward structure

This is not exact source-line enforcement because the cropped field target does not include the source plane itself. It is a source-side consistency penalty for the current reduced benchmark.

## What is not physics-informed here

The current hybrid path still does not:

- enforce the full 2D residual over the whole domain
- enforce full boundary conditions over the complete computational box
- encode Maxwell vector physics
- replace direct simulation

So the correct description remains:

- reduced Helmholtz-informed slab surrogate

not:

- full-domain PINN
- neural operator
- Maxwell-level physics model

## Loss structure

The current enhanced training loss is

\[
\mathcal{L}
=
w_s \mathcal{L}_{scalar}
+
w_f \mathcal{L}_{field}
+
w_r \mathcal{L}_{residual}
+
w_b \mathcal{L}_{boundary}
+
w_u \mathcal{L}_{source}.
\]

where:

- `L_scalar` is MSE on the scalar slab-response targets
- `L_field` is MSE on the cropped complex centerline field
- `L_residual` is the reduced discrete Helmholtz residual
- `L_boundary` is a backward-wave penalty in the transmitted-side boundary window
- `L_source` is a source-side forward-wave consistency penalty

The main shipped Model C config currently uses:

- `residual_loss_weight = 0.05`
- `boundary_loss_weight = 0.01`
- `source_loss_weight = 0.05`
- `boundary_region_width = 4`
- `source_region_index = 10`

## Dataset preparation

The hybrid dataset is still built from the existing scalar slab dataset rather than rerunning the solver from scratch.

For each sample, Neon now stores:

- tabular design parameters
- cropped centerline field target
- slab epsilon profile along that line
- residual physics mask
- background-region mask
- source-side background mask
- transmission-side background mask
- reference residual statistics
- linked grid, source, and absorber metadata needed by the new loss terms

This keeps the workflow backward-compatible with the older reduced-residual setup while exposing the metadata needed for Model C.

## Current benchmark snapshot

From `output/ai/slab_hybrid_enhanced_study/full_model_comparison.csv`:

- Model A test mean MAE: `0.1548`
- Model B test mean MAE: `0.1616`
- Model C test mean MAE: `0.1522`
- Model A OOD mean MAE: `0.2627`
- Model B OOD mean MAE: `0.2802`
- Model C OOD mean MAE: `0.2653`

So Model C improves on Model B both in-domain and on the current OOD probe, but it still does not beat the simpler baseline on OOD.

The current full-data component ablation is also informative:

- removing the source-aware term worsens test mean MAE from `0.1522` to `0.1625`
- removing the boundary-aware term changes test mean MAE only from `0.1522` to `0.1521`

That means the source-aware term is currently the more useful new physics term on this slab benchmark.

## Ensemble and active-learning extensions

The hybrid stack now supports deep ensembles and design-level active learning on the benchmark-facing scalar target set.

Current 5-member Model C ensemble results from `output/ai/slab_hybrid_enhanced_ensemble_eval/ensemble_evaluation_summary.json`:

- test mean MAE: `0.1155`
- OOD mean MAE: `0.1293`
- test overall uncertainty-error correlation: `-0.2913`
- OOD overall uncertainty-error correlation: `0.2458`
- overall mean predictive std rises from `0.0129` on test to `0.0258` on the OOD probe

That is useful but limited:

- the ensemble spread does grow off-domain on average
- the error-ranking signal is mixed and is not strong enough to claim calibration

Current reduced-budget Model C active-learning results from `output/ai/slab_active_learning_model_c/active_learning_summary.json`:

- 4 labeled train designs:
  - test mean MAE `0.1367`
  - OOD mean MAE `0.1267`
- 6 labeled train designs after uncertainty acquisition:
  - test mean MAE `0.1308`
  - OOD mean MAE `0.1362`

So Model C improves on held-out test error in that reduced-budget loop, but it does not improve the shipped OOD probe.

## Commands

Prepare the hybrid datasets:

```bash
.venv/bin/python examples/ai/scripts/prepare_hybrid_dataset.py --config examples/ai/configs/slab_hybrid_dataset_demo.json
.venv/bin/python examples/ai/scripts/prepare_hybrid_dataset.py --config examples/ai/configs/slab_hybrid_dataset_ood_probe.json
.venv/bin/python examples/ai/scripts/prepare_hybrid_dataset.py --config examples/ai/configs/slab_hybrid_dataset_benchmark.json
.venv/bin/python examples/ai/scripts/prepare_hybrid_dataset.py --config examples/ai/configs/slab_hybrid_dataset_ood_benchmark.json
```

Train and evaluate Models B and C:

```bash
.venv/bin/python examples/ai/scripts/train_hybrid_model.py --config examples/ai/configs/slab_hybrid_train.json
.venv/bin/python examples/ai/scripts/evaluate_hybrid_model.py --config examples/ai/configs/slab_hybrid_eval.json
.venv/bin/python examples/ai/scripts/train_hybrid_model.py --config examples/ai/configs/slab_hybrid_train_enhanced.json
.venv/bin/python examples/ai/scripts/evaluate_hybrid_model.py --config examples/ai/configs/slab_hybrid_eval_enhanced.json
.venv/bin/python examples/ai/scripts/train_ensemble.py --config examples/ai/configs/slab_hybrid_benchmark_ensemble.json
.venv/bin/python examples/ai/scripts/evaluate_ensemble.py --config examples/ai/configs/slab_hybrid_benchmark_ensemble_eval.json
.venv/bin/python examples/ai/scripts/train_ensemble.py --config examples/ai/configs/slab_hybrid_enhanced_ensemble.json
.venv/bin/python examples/ai/scripts/evaluate_ensemble.py --config examples/ai/configs/slab_hybrid_enhanced_ensemble_eval.json
.venv/bin/python examples/ai/scripts/run_active_learning.py --config examples/ai/configs/slab_active_learning_model_c.json --build-dir ./build
.venv/bin/python examples/ai/scripts/run_passive_vs_active_study.py --config examples/ai/configs/slab_passive_vs_active_abc.json --build-dir ./build
.venv/bin/python examples/ai/scripts/run_uncertainty_inverse_design.py --config examples/ai/configs/slab_uncertainty_inverse_design.json --build-dir ./build
```

Run the enhanced comparison and ablations:

```bash
.venv/bin/python examples/ai/scripts/run_hybrid_enhanced_study.py --config examples/ai/configs/slab_hybrid_enhanced_study.json
```

Run the inverse-design demos:

```bash
.venv/bin/python examples/ai/scripts/run_hybrid_inverse_design.py --config examples/ai/configs/slab_hybrid_inverse_design_demo.json --build-dir ./build
.venv/bin/python examples/ai/scripts/run_hybrid_inverse_design.py --config examples/ai/configs/slab_hybrid_inverse_design_enhanced.json --build-dir ./build
.venv/bin/python examples/ai/scripts/run_hybrid_inverse_design_comparison.py --config examples/ai/configs/slab_hybrid_inverse_design_comparison.json --build-dir ./build
```

## Outputs

The hybrid workflow now writes:

- `hybrid_dataset.npz`
- `dataset_metadata.json`
- `best_checkpoint.pt`
- `history.csv`
- `loss_curve.png`
- `metrics_*.json`
- `scalar_predictions_*.csv`
- `physics_statistics_*.csv`
- `residual_statistics_*.csv`
- parity plots
- residual histograms
- field comparison plots
- ensemble prediction tables
- active-learning round summaries
- A/B/C comparison summaries
- reduced-data summaries
- inverse-design comparison summaries

## Current limitations

- slab family only
- centerline field only
- reduced 1D residual only
- boundary-aware term is still a local outgoing-wave proxy
- source-aware term is source-side consistency, not exact source-plane enforcement
- no claim of reliable extrapolation
- no claim of full-domain PDE enforcement
- no claim that the current ensemble spread is calibrated
- no claim that active learning is uniformly better than passive acquisition on this benchmark
