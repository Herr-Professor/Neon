# Validation Notes

Neon v1 includes verification and validation steps, but they remain intentionally modest. The code should not be described as fully validated for production nanophotonics research.

## What is currently checked

## 1. Unit-level checks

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

- no broad external benchmark suite for the scalar PML yet
- no full-vector Maxwell benchmark
- no dispersive reference data yet
- no automated convergence study in the C++ test suite
- no general rigorous power-normalization workflow for arbitrary structures

The [examples/scripts/validate_suite.py](../examples/scripts/validate_suite.py) script is the current starting point for routine milestone checks.

For the learned-model milestones, separate notes are in [docs/ai/validation.md](ai/validation.md) and [docs/ai/hybrid/validation.md](ai/hybrid/validation.md). Those checks remain surrogate-specific and should not be conflated with direct solver validation.
