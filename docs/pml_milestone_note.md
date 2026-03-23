# PML Milestone Note

## Formulation chosen

This milestone adds a scalar stretched-coordinate PML for the existing 2D Helmholtz model. The implementation uses complex coordinate stretches \(s_x(x)\) and \(s_y(y)\) and assembles the divergence-form operator

\[
\partial_x \left( \frac{s_y}{s_x} \partial_x E \right)
+
\partial_y \left( \frac{s_x}{s_y} \partial_y E \right)
+
k_0^2 \varepsilon_r s_x s_y E
=
s_x s_y f.
\]

This is a more principled scalar absorber than the legacy sponge, but it is still specific to the current scalar Helmholtz model and should not be described as a general Maxwell PML.

## Key files changed

- `include/neon/Config.hpp`
- `include/neon/BoundaryCondition.hpp`
- `include/neon/HelmholtzAssembler.hpp`
- `include/neon/LinearSolver.hpp`
- `include/neon/PostProcessor.hpp`
- `include/neon/OutputManager.hpp`
- `src/io/Config.cpp`
- `src/physics/BoundaryCondition.cpp`
- `src/solver/HelmholtzAssembler.cpp`
- `src/solver/LinearSolver.cpp`
- `src/post/PostProcessor.cpp`
- `src/io/OutputManager.cpp`
- `src/core/Simulation.cpp`
- `tests/`
- `examples/configs/`
- `examples/scripts/validate_suite.py`

## Build

```bash
cmake -S . -B build -DNEON_BUILD_TESTS=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

## Run old and new absorber modes

New scalar PML path:

```bash
./build/neon_run --config examples/configs/case_a_homogeneous.json
```

Legacy sponge path:

```bash
./build/neon_run --config examples/configs/case_a_homogeneous_legacy_sponge.json
```

Iterative solver example:

```bash
./build/neon_run --config examples/configs/case_a_homogeneous_iterative.json
```

## Compare results

The main comparison workflow is:

```bash
./examples/scripts/validate_suite.py ./build
```

That script currently reports:

- homogeneous sponge vs PML backscatter ratios
- a homogeneous PML thickness study
- slab interior-field stability across two PML thickness choices

The machine-readable summary is written to `output/validation/pml_validation_summary.csv`.
