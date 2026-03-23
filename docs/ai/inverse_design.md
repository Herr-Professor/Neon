# Inverse Design Notes

## Scope

Neon currently exposes four learned screening paths for the slab family:

- a data-driven scalar surrogate
- a hybrid Model B scalar-and-centerline surrogate
- a hybrid Model C scalar-and-centerline surrogate
- an uncertainty-aware ensemble screening workflow

These are screening workflows, not mature inverse-design optimizers.

## Workflow

The current learned-design loop is:

1. load a trained surrogate or ensemble
2. evaluate a dense grid of slab thickness and permittivity values at a fixed wavelength
3. score candidates against requested scalar targets
4. rerun the best candidates with the direct Neon solver
5. record predicted-versus-direct discrepancies

The direct rerun is required. It is not optional validation.

## Objective

The current objective is a weighted sum of normalized absolute deviations between predicted scalar targets and requested target values.

Typical targets in the newer benchmark-facing configs are:

- `benchmark_normalized_transmission`
- `normalized_peak_intensity`

Legacy configs using `normalized_transmission` are still retained for backward compatibility.

This is a practical screening objective only. It should not be interpreted as a rigorous design functional for general nanophotonic devices.

## Available commands

Data-driven screening:

```bash
.venv/bin/python examples/ai/scripts/run_inverse_design.py --config examples/ai/configs/slab_inverse_design_demo.json --build-dir ./build
```

Hybrid screening:

```bash
.venv/bin/python examples/ai/scripts/run_hybrid_inverse_design.py --config examples/ai/configs/slab_hybrid_inverse_design_demo.json --build-dir ./build
```

Uncertainty-aware ensemble screening:

```bash
.venv/bin/python examples/ai/scripts/run_uncertainty_inverse_design.py --config examples/ai/configs/slab_uncertainty_inverse_design.json --build-dir ./build
```

## Outputs

Single-model workflows write:

- `screening_candidates.csv`
- `reevaluated_candidates.csv`
- `inverse_design_summary.json`
- `objective_landscape.png`

The uncertainty-aware workflow also writes:

- `ensemble_screening_candidates.csv`
- `single_model_screening_candidates.csv`
- `ensemble_direct_eval_reevaluated.csv`
- `single_model_direct_eval_reevaluated.csv`
- `uncertainty_inverse_design_summary.json`
- `uncertainty_ranking_landscape.png`

The reevaluated tables are the important ones. That is where surrogate predictions are checked against fresh direct solver outputs.

## How to read the results

- treat the screening candidate tables as fast ranking tables only
- inspect the reevaluated tables before concluding that a candidate is useful
- compare `predicted_*` versus `direct_*` columns
- use the direct objective, not just the surrogate objective, when selecting a reported candidate
- for the uncertainty-aware workflow, inspect both the mean objective and the uncertainty penalty before trusting the ranking

## Current snapshots

The older A/B/C comparison in `output/ai/slab_inverse_design_comparison` still matters:

- Model A best reevaluated direct objective: `0.4732`
- Model B best reevaluated direct objective: `0.1653`
- Model C best reevaluated direct objective: `0.4238`

That comparison uses the earlier shipped screening target and still shows that Model B produced the best direct candidate there.

The new uncertainty-aware benchmark-target comparison in `output/ai/slab_uncertainty_inverse_design/uncertainty_inverse_design_summary.json` answers a narrower question:

- conservative Model C ensemble ranking best direct objective: `0.5364`
- single Model C ranking best direct objective: `0.5462`

So the conservative ensemble ranking improved the best directly reevaluated objective by about `0.0099` on that shipped benchmark-target scan.

## Current limitations

- slab family only
- dense-grid screening only
- no gradient-based design loop
- no fabrication constraints
- uncertainty-aware ranking is still just a heuristic ranking mode
- no guarantee that either learned model preserves candidate ordering near the edges of the training domain

Hybrid-specific notes are in [hybrid/inverse_design.md](hybrid/inverse_design.md).
