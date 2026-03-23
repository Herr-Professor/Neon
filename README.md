# Neon

Neon is a C++20 scalar 2D frequency-domain Helmholtz solver with a Python ML layer for slab-family surrogate, hybrid, uncertainty, and inverse-design experiments on a controlled benchmark. It is for researchers who want an end-to-end codebase they can validate, rerun, and inspect without replacing the direct PDE solver as the reference path. The repository is organized around one question: does this training pipeline produce a surrogate model you can actually trust? It is not a full-vector Maxwell solver or a general photonics toolkit.

Blog:   https://herr-professor.github.io/blog/neon-so-far/
Paper:  Toward Trustworthy Surrogate Models for Electromagnetic Simulation: A Systematic Evaluation of Physics-Informed Training, Uncertainty, and Active Learning on a Controlled Benchmark — in preparation
Model:  https://huggingface.co/Herrprofessor/Neon
Docs:   docs/

## Scientific Scope

Neon solves the scalar model

$$
\nabla^2 E_z(x, y) + k_0^2 \varepsilon_r(x, y) E_z(x, y) = s(x, y),
\qquad
k_0 = \frac{2\pi}{\lambda}.
$$

The current boundary treatment is

$$
\partial_x \left( \frac{s_y}{s_x} \partial_x E \right)
+
\partial_y \left( \frac{s_x}{s_y} \partial_y E \right)
+
k_0^2 \varepsilon_r s_x s_y E
=
s_x s_y f.
$$

This is a scalar out-of-plane field formulation with isotropic scalar relative permittivity, uniform magnetic permeability, monochromatic steady-state excitation, and a regular Cartesian grid. The present absorber and benchmark-facing normalization claims are only intended for the current scalar slab family.

## Repository Structure

```text
.
├── CMakeLists.txt
├── include/neon
├── src
│   ├── core
│   ├── geometry
│   ├── io
│   ├── physics
│   ├── post
│   ├── solver
│   └── validation
├── tests
│   ├── test_boundary.cpp
│   ├── test_config.cpp
│   ├── test_geometry.cpp
│   ├── test_solver.cpp
│   └── python
├── ai
│   ├── active_learning
│   ├── benchmark
│   ├── data_generation
│   ├── datasets
│   ├── ensemble
│   ├── field_models
│   ├── hybrid
│   ├── hybrid_inverse_design
│   ├── inference
│   ├── inverse_design
│   ├── models
│   ├── operators
│   ├── physics_losses
│   └── training
├── examples
│   ├── configs
│   ├── scripts
│   └── ai
│       ├── configs
│       └── scripts
├── docs
│   ├── formulation.md
│   ├── validation.md
│   ├── roadmap.md
│   ├── pml_milestone_note.md
│   └── ai
└── requirements.txt
```

## Dependencies

### C++ stack

- CMake
- C++ compiler
- [Eigen](https://eigen.tuxfamily.org/)
- [nlohmann/json](https://github.com/nlohmann/json)
- [Catch2](https://github.com/catchorg/Catch2)

### Python stack

- Python 3
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/)
- [PyTorch](https://pytorch.org/)

## Build And Setup

### Build

```bash
cmake -S . -B build -DNEON_BUILD_TESTS=ON
cmake --build build -j4
```

### Python environment

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Test suite

```bash
ctest --test-dir build --output-on-failure
```

Current status: `12/12` tests passed.

## Run Commands

### Solver

```bash
./build/neon_run --config examples/configs/case_a_homogeneous.json
./build/neon_run --config examples/configs/case_a_homogeneous_legacy_sponge.json
./build/neon_run --config examples/configs/case_a_homogeneous_iterative.json
./build/neon_run --config examples/configs/case_b_dielectric_slab.json
./build/neon_run --config examples/configs/case_c_resonant_cavity.json
./build/neon_run --config examples/configs/case_d_plasmonic_inclusion.json
./examples/scripts/run_case.sh ./build examples/configs/case_a_homogeneous.json
./examples/scripts/run_all_examples.sh ./build
./examples/scripts/validate_suite.py ./build
python3 examples/scripts/plot_field.py output/case_a_homogeneous
python3 examples/scripts/plot_sweep.py output/case_b_dielectric_slab/sweep_summary.csv
```

### AI workflow

```bash
./examples/ai/scripts/run_ai_demo.sh ./build ./.venv/bin/python
.venv/bin/python examples/ai/scripts/generate_dataset.py --config examples/ai/configs/slab_dataset_demo.json --build-dir ./build
.venv/bin/python examples/ai/scripts/generate_dataset.py --config examples/ai/configs/slab_dataset_ood_probe.json --build-dir ./build
.venv/bin/python examples/ai/scripts/train_surrogate.py --config examples/ai/configs/slab_surrogate_train.json
.venv/bin/python examples/ai/scripts/train_surrogate.py --config examples/ai/configs/slab_surrogate_train_limited.json
.venv/bin/python examples/ai/scripts/train_surrogate.py --config examples/ai/configs/slab_surrogate_train_active.json
.venv/bin/python examples/ai/scripts/evaluate_surrogate.py --config examples/ai/configs/slab_surrogate_eval.json
.venv/bin/python examples/ai/scripts/train_ensemble.py --config examples/ai/configs/slab_surrogate_ensemble.json
.venv/bin/python examples/ai/scripts/evaluate_ensemble.py --config examples/ai/configs/slab_surrogate_ensemble_eval.json
.venv/bin/python examples/ai/scripts/run_inverse_design.py --config examples/ai/configs/slab_inverse_design_demo.json --build-dir ./build
```

### Hybrid workflow

```bash
./examples/ai/scripts/run_hybrid_demo.sh ./build ./.venv/bin/python
.venv/bin/python examples/ai/scripts/prepare_hybrid_dataset.py --config examples/ai/configs/slab_hybrid_dataset_demo.json
.venv/bin/python examples/ai/scripts/prepare_hybrid_dataset.py --config examples/ai/configs/slab_hybrid_dataset_ood_probe.json
.venv/bin/python examples/ai/scripts/prepare_hybrid_dataset.py --config examples/ai/configs/slab_hybrid_dataset_benchmark.json
.venv/bin/python examples/ai/scripts/prepare_hybrid_dataset.py --config examples/ai/configs/slab_hybrid_dataset_ood_benchmark.json
.venv/bin/python examples/ai/scripts/train_hybrid_model.py --config examples/ai/configs/slab_hybrid_train.json
.venv/bin/python examples/ai/scripts/train_hybrid_model.py --config examples/ai/configs/slab_hybrid_train_limited.json
.venv/bin/python examples/ai/scripts/train_hybrid_model.py --config examples/ai/configs/slab_hybrid_train_benchmark.json
.venv/bin/python examples/ai/scripts/train_hybrid_model.py --config examples/ai/configs/slab_hybrid_train_benchmark_active.json
.venv/bin/python examples/ai/scripts/train_hybrid_model.py --config examples/ai/configs/slab_hybrid_train_enhanced.json
.venv/bin/python examples/ai/scripts/train_hybrid_model.py --config examples/ai/configs/slab_hybrid_train_enhanced_benchmark.json
.venv/bin/python examples/ai/scripts/train_hybrid_model.py --config examples/ai/configs/slab_hybrid_train_enhanced_benchmark_active.json
.venv/bin/python examples/ai/scripts/evaluate_hybrid_model.py --config examples/ai/configs/slab_hybrid_eval.json
.venv/bin/python examples/ai/scripts/evaluate_hybrid_model.py --config examples/ai/configs/slab_hybrid_eval_limited.json
.venv/bin/python examples/ai/scripts/evaluate_hybrid_model.py --config examples/ai/configs/slab_hybrid_eval_enhanced.json
.venv/bin/python examples/ai/scripts/run_hybrid_ablation.py --config examples/ai/configs/slab_hybrid_ablation_limited.json
.venv/bin/python examples/ai/scripts/run_hybrid_data_efficiency_ablation.py --config examples/ai/configs/slab_hybrid_data_efficiency_ablation.json
.venv/bin/python examples/ai/scripts/run_hybrid_enhanced_study.py --config examples/ai/configs/slab_hybrid_enhanced_study.json
.venv/bin/python examples/ai/scripts/train_ensemble.py --config examples/ai/configs/slab_hybrid_benchmark_ensemble.json
.venv/bin/python examples/ai/scripts/evaluate_ensemble.py --config examples/ai/configs/slab_hybrid_benchmark_ensemble_eval.json
.venv/bin/python examples/ai/scripts/train_ensemble.py --config examples/ai/configs/slab_hybrid_enhanced_ensemble.json
.venv/bin/python examples/ai/scripts/evaluate_ensemble.py --config examples/ai/configs/slab_hybrid_enhanced_ensemble_eval.json
.venv/bin/python examples/ai/scripts/run_active_learning.py --config examples/ai/configs/slab_active_learning_model_c.json --build-dir ./build
.venv/bin/python examples/ai/scripts/run_passive_vs_active_study.py --config examples/ai/configs/slab_passive_vs_active_abc.json --build-dir ./build
.venv/bin/python examples/ai/scripts/run_uncertainty_inverse_design.py --config examples/ai/configs/slab_uncertainty_inverse_design.json --build-dir ./build
.venv/bin/python examples/ai/scripts/run_hybrid_inverse_design.py --config examples/ai/configs/slab_hybrid_inverse_design_demo.json --build-dir ./build
.venv/bin/python examples/ai/scripts/run_hybrid_inverse_design.py --config examples/ai/configs/slab_hybrid_inverse_design_enhanced.json --build-dir ./build
.venv/bin/python examples/ai/scripts/run_hybrid_inverse_design_comparison.py --config examples/ai/configs/slab_hybrid_inverse_design_comparison.json --build-dir ./build
```

### External validation

```bash
./build/neon_run --config examples/configs/case_b_dielectric_slab.json
.venv/bin/python tests/python/tmm_comparison.py
.venv/bin/python tests/python/ceviche_comparison.py
.venv/bin/python tests/python/ood_degradation_check.py --build-dir ./build
```

## Current Limitations

- scalar 2D Helmholtz model only
- current PML is scalar-model-specific
- benchmark-facing slab normalization is only justified for the current normal-incidence scalar slab family
- slab family only for the ML layer
- ensemble spread is not a calibrated uncertainty guarantee
- shipped active-learning comparison is reduced-budget and single-seed
- no claim of reliable extrapolation outside the recorded parameter domain
- hybrid physics terms are reduced centerline and 1D proxy losses rather than full-domain constraints
- inverse design is dense-grid screening rather than a mature optimizer
- direct solver confirmation remains mandatory

## External Validation Results

- TMM: legacy proxy-normalized mean |delta_T| 0.227910, mean |delta_R| 0.066239, FAIL
- TMM: benchmark-facing slab-normalized mean |delta_T| 0.048891, mean |delta_R| 0.048891, PASS
- Ceviche: normalized field MAE 1.119945, field magnitude correlation 0.873678, FAIL, documented
- OOD: transmission 0.175670 in-domain vs 0.274868 OOD, reflection 0.077567 in-domain vs 0.160821 OOD, intensity 0.211052 in-domain vs 0.161044 OOD, overall 0.154763 in-domain vs 0.198911 OOD, MILD DEGRADATION

## Key Output Artifacts

```text
output/validation/pml_validation_summary.csv
output/validation/tmm_comparison_summary.csv
output/validation/ceviche_comparison_summary.json
output/validation/ood_degradation_summary.csv
output/ai/slab_surrogate/training_summary.json
output/ai/slab_surrogate_eval/evaluation_summary.json
output/ai/slab_surrogate_ensemble_eval/ensemble_evaluation_summary.json
output/ai/slab_hybrid/training_summary.json
output/ai/slab_hybrid_enhanced/training_summary.json
output/ai/slab_hybrid_enhanced_benchmark/training_summary.json
output/ai/slab_hybrid_enhanced_study/study_summary.json
output/ai/slab_hybrid_enhanced_study/full_model_comparison.csv
output/ai/slab_hybrid_enhanced_study/weight_sensitivity.csv
output/ai/slab_hybrid_enhanced_study/reduced_data_summary.csv
output/ai/slab_hybrid_enhanced_ensemble_eval/ensemble_evaluation_summary.json
output/ai/slab_active_learning_model_c/active_learning_summary.json
output/ai/slab_passive_vs_active_abc/study_summary.json
output/ai/slab_uncertainty_inverse_design/uncertainty_inverse_design_summary.json
output/ai/slab_inverse_design_comparison/comparison_summary.json
```
