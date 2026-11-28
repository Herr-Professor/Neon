# Neon Phase 1 Solver Audit (closeout)

Date: 2026-08-10
Auditor environment: macOS (darwin), Apple Clang 21.0.0, CMake 4.2.3, Python 3.14.3
Build: `build_audit/` (fresh Release rebuild of the Phase 1 tree; replaces the Phase 0 audit build)
Solver hash: `1dabdb1` is the last committed base; all Phase 1 changes are uncommitted working-tree changes, so `1dabdb1` does NOT identify the audited solver state. The audited state is the working tree as of 2026-08-11 (files listed in the audit trail below); once the Phase 1 commit is authorized, replace this line with the actual commit hash and re-verify (the expected changes are the C++/docs edits only, no numerics). The 2026-08-11 W0 correction (full-ring periodic line source, below) supersedes the 2026-08-10 closeout numbers in this file.

## 1. Environment

| Component | Version |
|---|---|
| C++ compiler | Apple Clang 21.0.0 (clang-2100.1.1.101) |
| CMake | 4.2.3 |
| Python | 3.14.3 (`.venv`) |
| numpy | 2.4.3 |
| scipy | 1.17.1 |
| Eigen | 3.4.0 (FetchContent) |
| Catch2 | 3.5.4 (FetchContent) |

## 2. Build and native tests

- Clean configure+build in `build_audit/` (Release): success, no warnings reported.
- `./build_audit/neon_tests`: **19/19 test cases, 307 assertions passed**.
- `ctest --test-dir build_audit -j4 --output-on-failure`: **24/24 passed** (19 C++ cases + 4 Python smoke tests + `neon_mie_reference`). Timing: ~2 min with `-j4` on the audit machine; sequential `ctest` takes ~6 min (383 s on the Mie case alone), so the parallel flag is required to reproduce the fast timing.

## 3. Validation results (Release build)

### 3.1 Manufactured-solution operator test (`tests/test_observables.cpp`)

Forcing `f = (k0^2 eps - a^2 - b^2) E_mms` with `E_mms = sin(pi mx x'/Lx) sin(pi my y'/Ly)`; relative L2 error of the numeric field vs analytic, observed order p on each interval (4 grids: dx = 0.05, 0.025, 0.0125, 0.00625 over a 2.0 x 1.0 box; direct-LU residual < 1e-10 at every resolution).

| case | err(0.05) | p 0.05->0.025 | p 0.025->0.0125 | p 0.0125->0.00625 |
|---|---|---|---|---|
| real eps (1,1) Dirichlet | 3.16e-4 | 1.9988 | 1.9997 | 1.9999 |
| complex eps 1.5-0.3i (1,1) | 1.94e-4 | 1.9989 | 1.9997 | 1.9999 |
| real eps (2,2) Dirichlet | 1.09e-2 | 1.9848 | 1.9962 | 1.9990 |
| real eps (1,2) periodic-y | 8.34e-3 | 1.9874 | 1.9968 | 1.9992 |

Observed order on the finest interval in (1.7, 2.3) as required; residual < 1e-10 at all 16 runs.

### 3.2 Slab vs analytic TMM (`test_validation.cpp`, dx refinement, periodic-y)

| dx | \|dT\| | \|dR\| | closure |
|---|---|---|---|
| 0.05 | 1.11e-3 | 1.08e-3 | -3.05e-5 |
| 0.025 | 1.06e-3 | 9.60e-4 | 1.01e-4 |
| 0.0125 | 1.14e-4 | 1.50e-4 | 3.55e-5 |
| 0.00625 | 4.79e-6 | 1.36e-5 | -8.76e-6 |

The coarsest grid carries the 5-point-stencil discretization error (~0.11% in T at dx = 0.05; the mid-resolution dT ~1.1e-3 plateau is the grid-snapped-thickness noise of the analytic reference, ~1e-3 in thickness units of dx). Monotone trend within a 5e-5 slack; closure < 5e-3 everywhere. The earlier 0.44% at dx = 0.05 (2026-08-10) was inflated by the unsourced periodic seam row; with the full-ring source the incident wave is exactly y-uniform and the honest coarse-grid error is 0.11%.

### 3.3 PML calibration (`test_validation.cpp`, homogeneous periodic-y box)

| cells / stretch | measured reflection | continuum theory exp(-2 k0 int sigma) |
|---|---|---|
| 8 / 2 | 1.294e-1 | 1.296e-1 |
| 12 / 3 | 9.47e-3 | 1.01e-2 |
| 16 / 3 | 1.49e-3 | 2.18e-3 |
| 24 / 4 | 8.36e-4 | 4.74e-6 |

The discrete reflection floor (~8e-4 at this grid) does not shrink with thickness; monotone improvement holds to within the floor oscillation. PML requirement: measured < 3 x theory + 2e-3 floor at all settings, floor value < 5e-3 at the benchmark setting (16 cells / stretch 3 measured 1.49e-3).

### 3.4 Mie cylinder (periodic-y box, dx = 0.05, k0 a ~ 0.38, TM_z)

- Isolated-cylinder coefficients `a_n` vs scipy: < 1e-8 (real and complex indices).
- Periodic-array amplitudes `A'_n` vs scipy reference: < 1e-8; large-period (1e7) self-check: < 3e-5 on amplitudes, < 1e-3 on the field ratio.
- C++ analytic field ratio vs scipy: < 1e-8 at all 9 observation points.
- FDFD field ratio `E_tot/E_inc` vs analytic: worst error 0.65% across the 9 points (observed 0.24-0.65%, tolerance 5%); the error is dominated by the 5-point-stencil discretization at dx = 0.05.

### 3.5 Multilayer TMM

- Transfer-matrix vs single-slab analytic: < 1e-12.
- High-low-high Fabry-Perot stack FDFD vs TMM: |dT| = 2.1e-3, |dR| = 1.8e-3 (T = 0.4743 vs TMM 0.4764, R = 0.5254 vs 0.5236, closure 3.0e-4).

## 4. Known limitations (Phase 1 scope)

- Scalar TM_z (E-polarization) only; no TE_z (needs the `div((1/eps) grad H_z)` operator), no full-vector Maxwell.
- Normal incidence only for the validated observables; oblique incidence has no validated reference.
- T/R observables valid for full-height structures in the periodic-y geometry (the y-ring makes the incident wave exactly uniform); flux-based power normalization for arbitrary finite-height structures is out of scope.
- Energy closure is an auxiliary consistency metric (asserted < 5e-3), not a rigorous power balance.
- The manufactured-solution test covers the uniform-permittivity operator and the periodic-y ring; the PML stretch and the material-interface stencils are covered indirectly by the Mie/TMM/PML tests, not by manufactured forcing.

## 5. Reproduction commands

```bash
cmake -S . -B build_audit -DCMAKE_BUILD_TYPE=Release
cmake --build build_audit -j4
./build_audit/neon_tests            # 19/19, 307 assertions
./build_audit/neon_tests "[solver][validation]" -s   # manufactured tables
ctest --test-dir build_audit -j4 --output-on-failure # 24/24 (use -j4 for timing)
.venv/bin/python tests/python/mie_reference.py       # scipy cross-check + JSON regen
```

## 6. Audit trail

- Phase 0 baseline audit (2026-08-09): `paper/baseline_audit.md` — reproduced every stored headline to machine precision.
- Phase 1 work: Mie array-amplitude fix, manufactured-solution operator test, periodic-y seam fix (see `paper/progress.md` for details and rationale), TE/TM + observables-scope notes (`docs/formulation.md`), and this closeout audit.
- W0 correction (2026-08-11, the single permitted Phase 1 code change for the benchmark milestone): the plane-wave line source now injects into every unique periodic ring row (0..ny-2) instead of 1..ny-2, matching the ring topology; periodic test configs and helpers updated to the full ring; new regression test pins the rhs equality across ring rows and the y-uniformity of the solved field. Re-measured values in sections 3.2-3.5 supersede the 2026-08-10 closeout numbers.
- Known issues and protocol-deviation incidents: `paper/known_issues.md`.
