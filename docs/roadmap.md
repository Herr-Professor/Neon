# Roadmap

## Current state

Neon now includes:

- the original legacy sponge absorber
- a scalar stretched-coordinate PML path for the current Helmholtz formulation
- CSV output plus optional legacy VTK export
- `SparseLU` and an optional `BiCGSTAB` path with fallback diagnostics
- a first Python AI workflow for slab-family surrogate modeling and surrogate-guided inverse-design screening
- a first hybrid AI + PDE workflow using reduced centerline field supervision and a Helmholtz-residual penalty

These additions improve the current scalar code path and the surrounding research workflow, but they do not change the scientific scope beyond the present 2D scalar Helmholtz model plus narrow learned surrogate layers.

## Near-term solver upgrades

- calibrate and benchmark the scalar PML more thoroughly
- add total-field/scattered-field source injection
- improve monitor normalization and power-like diagnostics
- add stronger iterative solver options and preconditioners
- add optional HDF5 output for larger runs

## Near-term AI upgrades

- broaden the slab-family dataset with cleaner normalization and uncertainty reporting
- compare the MLP baseline against simple non-neural regressors for calibration
- support surrogate retraining from multiple dataset versions without changing the solver path
- add better experiment summaries and dataset version stamps
- add explicit surrogate uncertainty or ensemble disagreement indicators before broader inverse-design use

## Near-term hybrid AI + PDE upgrades

- add boundary-aware or source-aware penalties so the hybrid loss is less underdetermined
- test low-dimensional field targets beyond the centerline, such as monitor-line fields or small cropped field windows
- compare reduced 1D residual losses against coarse-solver-plus-correction alternatives
- benchmark whether hybrid losses help more clearly in lower-data regimes
- add better diagnostics for loss-weight sensitivity and residual distribution shifts

## Physics upgrades

- complex dispersive material models from tabulated optical constants
- more complete TE/TM frequency-domain formulations with appropriate material coefficients
- vector frequency-domain Maxwell solver
- periodic and Bloch boundary conditions for metasurface-style studies

## Validation upgrades

- ~~automated grid-refinement studies~~ (done: slab TMM convergence in `tests/test_validation.cpp`)
- ~~broader slab and interface benchmark coverage~~ (done: multilayer/Fabry-Perot TMM + Mie cylinder)
- ~~manufactured-solution testing for operator verification~~ (done: `tests/test_observables.cpp`; also exposed and fixed the periodic-y seam)
- TE/TM formulation notes and observables-scope definition (Phase 1 closeout)
- comparison against external reference data for resonant structures (ceviche comparison is a cautionary check; needs a proper 2D resonant case)
- more systematic surrogate hold-out and out-of-domain studies tied to solver-generated references

## Software upgrades

- stronger CLI options and batch parameter-study support
- richer logging and timing breakdowns
- optional thread-parallel assembly where it is clearly safe
- install rules and packaged releases
- cleaner packaging for the Python AI utilities
