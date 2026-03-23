# AI Overview

## Scope

Neon now has three connected AI layers built around the existing scalar Helmholtz solver:

- a data-driven slab-family surrogate for scalar response metrics
- a reduced hybrid AI + PDE workflow for centerline field prediction plus scalar response prediction
- ensemble, active-learning, and uncertainty-aware screening workflows built on top of those surrogates

The direct Neon solve remains the reference model in all cases.

## Layout

- `ai/benchmark`
  - benchmark-facing slab normalization helpers
- `ai/data_generation`
  - solver-driven dataset creation for the slab family
- `ai/datasets`
  - shared tabular loading, split handling, and normalization
- `ai/ensemble`
  - deep-ensemble training, aggregation, and uncertainty evaluation
- `ai/active_learning`
  - design-level passive and uncertainty-guided acquisition workflows
- `ai/models`
  - the data-driven MLP baseline
- `ai/training`
  - data-driven surrogate training loop and checkpointing
- `ai/inference`
  - data-driven inference, parity plots, and OOD checks
- `ai/inverse_design`
  - surrogate-guided screening and uncertainty-aware ranking
- `ai/operators`
  - reduced discrete Helmholtz operators used by the hybrid workflow
- `ai/physics_losses`
  - Helmholtz residual losses
- `ai/field_models`
  - hybrid centerline model
- `ai/hybrid`
  - hybrid dataset preparation, training, evaluation, and residual reporting
- `ai/hybrid_inverse_design`
  - hybrid-model screening with direct Neon reevaluation

## Data-driven baseline

The first AI milestone is still the simplest one:

- inputs:
  - slab thickness
  - slab relative permittivity real part
  - wavelength
- available scalar target sets:
  - legacy monitor-proxy targets:
    - `normalized_transmission`
    - `normalized_reflection`
    - `normalized_peak_intensity`
  - benchmark-facing slab targets for the current normal-incidence scalar slab family:
    - `benchmark_normalized_transmission`
    - `benchmark_normalized_reflection`
    - `normalized_peak_intensity`

The benchmark-facing target set is now the preferred choice for slab benchmarking, uncertainty studies, and active learning. The legacy proxy targets are still kept for backward compatibility.

## Hybrid workflow

The current hybrid milestone keeps the same slab-family inputs but adds field supervision and PDE-derived penalties:

- extra target:
  - a cropped complex centerline field from the direct solver
- extra model inputs during training and inference:
  - centerline coordinate positions
  - slab/background permittivity profile along that centerline
- extra loss terms:
  - a reduced discrete Helmholtz residual on the predicted centerline field
  - a boundary-aware outgoing-wave proxy term
  - a source-aware forward-wave consistency term

This is physics-informed in a specific and limited sense: the training loss explicitly uses operators and masks derived from the current scalar solver setting. It is not a full 2D residual loss, not a Maxwell-level constraint, and not a guarantee of broad generalization.

## Ensemble uncertainty and active learning

Neon now includes a simple uncertainty layer based on deep ensembles.

- the shipped standalone ensemble workflows use 5 members
- predictive uncertainty is the per-target standard deviation across ensemble members
- this is ensemble disagreement, not a formal uncertainty guarantee

The same ensemble layer is used inside the slab active-learning workflow:

- train on a small labeled design set
- score the remaining train-design pool with either random or uncertainty-guided acquisition
- rerun acquired designs with the direct Neon solver
- retrain and compare held-out test and OOD metrics under matched budgets

The shipped passive-vs-active comparison is intentionally reduced in cost:

- one selection seed
- 4 initial labeled train designs
- one acquisition round of 2 more train designs
- 3-member ensembles inside the active-learning loop

This keeps the workflow reproducible without pretending to be a broad final answer to the active-learning question.

## Commands

Data-driven workflow:

```bash
.venv/bin/python examples/ai/scripts/generate_dataset.py --config examples/ai/configs/slab_dataset_demo.json --build-dir ./build
.venv/bin/python examples/ai/scripts/train_surrogate.py --config examples/ai/configs/slab_surrogate_train.json
.venv/bin/python examples/ai/scripts/evaluate_surrogate.py --config examples/ai/configs/slab_surrogate_eval.json
.venv/bin/python examples/ai/scripts/run_inverse_design.py --config examples/ai/configs/slab_inverse_design_demo.json --build-dir ./build
.venv/bin/python examples/ai/scripts/train_ensemble.py --config examples/ai/configs/slab_surrogate_ensemble.json
.venv/bin/python examples/ai/scripts/evaluate_ensemble.py --config examples/ai/configs/slab_surrogate_ensemble_eval.json
```

Hybrid workflow:

```bash
.venv/bin/python examples/ai/scripts/prepare_hybrid_dataset.py --config examples/ai/configs/slab_hybrid_dataset_demo.json
.venv/bin/python examples/ai/scripts/train_hybrid_model.py --config examples/ai/configs/slab_hybrid_train.json
.venv/bin/python examples/ai/scripts/evaluate_hybrid_model.py --config examples/ai/configs/slab_hybrid_eval.json
.venv/bin/python examples/ai/scripts/run_hybrid_ablation.py --config examples/ai/configs/slab_hybrid_ablation_limited.json
.venv/bin/python examples/ai/scripts/run_hybrid_inverse_design.py --config examples/ai/configs/slab_hybrid_inverse_design_demo.json --build-dir ./build
.venv/bin/python examples/ai/scripts/prepare_hybrid_dataset.py --config examples/ai/configs/slab_hybrid_dataset_benchmark.json
.venv/bin/python examples/ai/scripts/prepare_hybrid_dataset.py --config examples/ai/configs/slab_hybrid_dataset_ood_benchmark.json
.venv/bin/python examples/ai/scripts/train_ensemble.py --config examples/ai/configs/slab_hybrid_benchmark_ensemble.json
.venv/bin/python examples/ai/scripts/train_ensemble.py --config examples/ai/configs/slab_hybrid_enhanced_ensemble.json
.venv/bin/python examples/ai/scripts/evaluate_ensemble.py --config examples/ai/configs/slab_hybrid_benchmark_ensemble_eval.json
.venv/bin/python examples/ai/scripts/evaluate_ensemble.py --config examples/ai/configs/slab_hybrid_enhanced_ensemble_eval.json
.venv/bin/python examples/ai/scripts/run_active_learning.py --config examples/ai/configs/slab_active_learning_model_c.json --build-dir ./build
.venv/bin/python examples/ai/scripts/run_passive_vs_active_study.py --config examples/ai/configs/slab_passive_vs_active_abc.json --build-dir ./build
.venv/bin/python examples/ai/scripts/run_uncertainty_inverse_design.py --config examples/ai/configs/slab_uncertainty_inverse_design.json --build-dir ./build
```

## Reading order

For the current repository state, the useful docs are:

- [overview.md](overview.md)
- [validation.md](validation.md)
- [inverse_design.md](inverse_design.md)
- [uncertainty.md](uncertainty.md)
- [active_learning.md](active_learning.md)
- [paper_milestone_note.md](paper_milestone_note.md)
- [hybrid/overview.md](hybrid/overview.md)
- [hybrid/validation.md](hybrid/validation.md)
- [hybrid/inverse_design.md](hybrid/inverse_design.md)

## Limitations

- slab family only
- scalar targets remain slab-benchmark-specific
- reduced centerline field only for the hybrid model
- ensemble spread is not a calibrated uncertainty guarantee
- shipped active-learning comparison is reduced-budget and single-seed
- no claim of reliable extrapolation outside the recorded parameter domain
- no claim that the learned models replace the direct solver
