# Validation Notes

Neon's validation suite lives in `tests/test_validation.cpp` (run via `ctest`/`neon_tests [validation]`); the older Python checks (`tests/python/*.py`, sections 1-7 below) remain as historical baseline checks.

## Current C++ validation suite (Phase 1)

All assertions in `tests/test_validation.cpp` pass; the analytic references are:

1. **PML calibration** — reflectivity vs. thickness/stretch for a homogeneous box, compared against the continuum absorption `exp(-2 k0 int sigma)`. The measured reflection follows the continuum prediction down to the discrete reflection floor of the finite-difference PML interface (~8e-4 at sigma_max = 4, 24 cells); the floor does not shrink with thickness, so strong-PML claims must respect it.
2. **Grid-refinement convergence vs. analytic TMM** — single-slab transmittance/reflectance over dx = 0.05..0.00625 with monotone error reduction and closure error < 5e-3.
3. **Multilayer TMM** — the transfer-matrix code (`neon::validation::multilayerSlabTransmission`) agrees with the single-slab result to 1e-12, and a high-low-high Fabry-Perot stack matches the FDFD to ~2e-3 on T and R. Two lessons encoded in the test: monitors must sit outside the structure, and a resonant cavity amplifies PML backscatter, so the x-PML must be physically wide (0.4+ lambda) even at fine resolution.
4. **Mie cylinder scattering** — the Bessel/Mie machinery is checked against scipy at several levels of precision: the Bessel functions themselves to ~1e-13, the isolated-cylinder TM_z coefficients `a_n` to 1e-9 (real and complex indices), the periodic-array self-consistent amplitudes `A'_n` to ~1e-8 (the Cesaro-averaged 1e5-term lattice sums set the roundoff budget), and the analytic field ratios to 1e-8. The 2D grid test compares the field ratio `E_tot/E_inc` at 9 points around a small cylinder (k0*a ~ 0.38) against the analytic TM Mie response. Design rationale (why the periodic box and the array response):

   - A Dirichlet box cannot host a clean plane-wave incident: the source excites standing y-modes that the y-PML damps only weakly for grazing modes, and a finite source aperture diffracts (~30% non-uniformity observed).
   - The periodic-y box yields an exact plane wave (full-height source, uniformity to ~1e-6), at the price that the scattered field wraps around the y-torus.
   - The analytic reference is therefore the Mie response of the infinite y-periodic array of identical cylinders: `sum_m sum_n i^n A_n H_n(k rho_m) exp(i n theta_m)`, where the self-consistent amplitudes `A_n` solve the coupled multiple-scattering system with Cesaro-regularized lattice sums (the image lattice is conditionally convergent; the sums are verified against the exponentially convergent spectral/Poisson representation to 0.1%). The test also runs a large-period self-check: with the images pushed out to `k0 d ~ 7.7e7`, the array amplitudes and field must collapse to the isolated-cylinder Mie values (`|delta| < 3e-5` on the amplitudes), which guards against coupling-phase/factor errors that leave a residual of order `2 |a_n|` (about 4e-3 in `A_1`) instead.
   - The incident phase is defined at the cylinder axis, so the total-field ratio carries the propagation phase `exp(-i k0 r cos(theta))` between observation and axis — omitting it breaks forward/backward agreement while leaving the side observation untouched.
   - With multiple-scattering between the cylinder and its images at the ~few-% level for k0*a ~ 0.38, the test asserts agreement to 5%; the measured FDFD-versus-analytic errors are 0.24-0.65% at the 9 observation points (dx = 0.05).
5. **Manufactured-solution operator verification** — the exact Helmholtz residual `(nabla^2 + k0^2 eps) E_mms` for the field `sin(pi mx x'/Lx) sin(pi my y'/Ly)` is injected as the forcing (mode `(1,1)` with real eps, `(1,1)` with complex eps 1.5-0.3i, `(2,2)` with real eps, and `(1,2)` with periodic-y) and the numeric field must converge to the analytic field at second order: dx = 0.05, 0.025, 0.0125, 0.00625 over a 2.0 x 1.0 box, with monotone errors, observed order on the finest interval in (1.7, 2.3), and a direct-LU residual < 1e-10. Measured orders: 1.9988 -> 1.9997 -> 1.9999 for the Dirichlet cases and 1.987 -> 1.997 -> 1.999 for the periodic-y case.
6. **Periodic-y seam** — with `periodic_y`, the y-direction is a ring of rows 0..ny-2 (period `ly`) and row ny-1 is the duplicate of row 0 via an explicit `u(ny-1) = u(0)` constraint row in the assembled system; only the x-walls are Dirichlet, and `Grid2D::neighborY` wraps row 0 with row ny-2. The grid test above pins this down: wrapping the interior rows 1..ny-2 instead (leaving rows 0/ny-1 pinned Dirichlet) made the effective y-period `ly - dy`, degrading the periodic-y convergence to first order (observed p = 1.0) with a seam residual `(u(ly-dy) - u(0))/dy^2` of ~123 at dx = 0.05; with the ring the periodic-y case converges at p -> 2. The seam must also index the dual-edge absorber profile consistently (the seam edge is the edge above row ny-2); indexing it as a phantom `-1` edge read out of bounds and made the factorization nondeterministically singular. Full-height line sources must inject into every unique ring row: the source y-clamp relaxes to row 0 for periodic-y grids (rows 0..ny-2, never the duplicate row ny-1); a regression test checks the identical rhs value on all ring rows and the y-uniformity of the solved field. Before this fix the seam row was left unsourced, which broke the y-translation invariance of the solved field and inflated the coarse-grid slab/TMM and Mie errors.

## Historical baseline checks (pre-Phase 1)

- config parsing and index resolution
- nested PML parameter parsing
- geometry-to-material assignment
- scalar PML profile generation
- legacy sponge material modification

## 2. Solver sanity checks

- homogeneous medium propagation produces finite fields and dominant forward signal at the monitors
- the homogeneous benchmark phase advance is compared against the expected background wavenumber as a consistency check

## 3. Absorber comparison checks

The current validation workflow includes a direct homogeneous-domain comparison between:

- the legacy sponge absorber
- the scalar stretched-coordinate PML

The primary success signal is reduced backscatter-related monitor ratios for the PML relative to the sponge in the same geometry.

## 4. PML sensitivity checks

The validation script also runs a homogeneous PML thickness study. This is not a proof of convergence, but it is meant to catch gross implementation bugs such as:

- reflection ratios increasing dramatically with thicker PML layers
- unstable or non-finite outputs when PML thickness changes

## 5. Interior-field stability checks

For the slab benchmark, the current validation compares two PML thickness choices and checks that the interior centerline intensity profile remains reasonably similar. This is a sanity check that the absorber is not obviously corrupting the interior solution.

## 6. Benchmark-facing slab normalization checks

The slab benchmark now distinguishes between:

- legacy monitor proxies:
  - `normalized_transmission`
  - `normalized_reflection`
- benchmark-facing scalar slab coefficients:
  - `benchmark_normalized_transmission`
  - `benchmark_normalized_reflection`

The benchmark-facing pair is intentionally narrow in scope. It is a closure-normalized scalar comparison for the current normal-incidence slab family, not a general rigorous flux normalization for arbitrary geometries.

On the current slab sweep:

- legacy proxy-normalized comparison to TMM remains poor:
  - mean `|delta_T| = 0.2279`
  - mean `|delta_R| = 0.0662`
  - mean signed bias stays positive for both terms
- benchmark-facing normalization materially improves the same comparison:
  - mean `|delta_T| = 0.0489`
  - mean `|delta_R| = 0.0489`
  - max `|delta_T| = 0.1000`
  - max `|delta_R| = 0.1000`

This makes the current slab benchmark comparison more defensible, but it should still be described accurately:

- improved scalar slab benchmark normalization
- not solved general power normalization

## 7. External comparison checks

The repository now includes three external validation scripts for the current benchmark stack:

- `tests/python/tmm_comparison.py`
- `tests/python/ceviche_comparison.py`
- `tests/python/ood_degradation_check.py`

Current status:

- the TMM comparison now passes for the benchmark-facing scalar slab normalization and still fails for the legacy proxy normalization
- the corrected `Ez`-to-`Ez` ceviche check remains below the current pass threshold, so it is retained as a cautionary external comparison rather than a success claim
- the OOD degradation script remains a learned-model stress check, not direct solver validation

## What currently counts as success

The milestone-level validation is considered successful when:

1. the homogeneous PML case shows lower backscatter ratios than the sponge case
2. the homogeneous phase-advance consistency check stays within the current tolerance
3. thicker PML settings do not make the homogeneous backscatter metrics worse
4. slab interior centerline intensity changes moderately, not catastrophically, across nearby PML thickness choices
5. benchmark-facing slab normalization improves TMM agreement relative to the legacy proxy path on the shipped slab sweep

## What would indicate a likely bug

These are warning signs that the absorber implementation or its use is likely wrong:

- the PML gives larger homogeneous-domain backscatter than the sponge benchmark
- the phase-advance check deteriorates badly when switching from sponge to PML
- thicker PML settings increase boundary contamination instead of reducing it
- slab interior fields change drastically for small PML-thickness changes
- solver diagnostics become non-finite or fallback behavior changes unexpectedly between nearly identical runs

## Recommended user checks

Before trusting a new case, check:

1. move structures farther from the absorber and confirm metrics do not change much
2. refine the grid and compare centerline fields and monitor proxies
3. compare against a homogeneous reference when quoting transmission or reflection proxies
4. inspect `summary.csv`, `run_metadata.json`, and `run.log` together

## Known validation gaps

- no full-vector Maxwell benchmark
- no dispersive reference data yet
- no general rigorous power-normalization workflow for arbitrary structures

The [examples/scripts/validate_suite.py](../examples/scripts/validate_suite.py) script is the current starting point for routine milestone checks.

For the learned-model milestones, separate notes are in [docs/ai/validation.md](ai/validation.md) and [docs/ai/hybrid/validation.md](ai/hybrid/validation.md). Those checks remain surrogate-specific and should not be conflated with direct solver validation.
