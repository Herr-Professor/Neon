# Hybrid Inverse Design Notes

## Current role

The hybrid inverse-design path still uses the hybrid models as screening tools for the same slab family used in training.

It does not optimize directly against the PDE solver. It screens with a surrogate and then reruns the best candidates with the direct Neon solver.

The current repository now supports:

- Model B:
  - current hybrid = residual-only physics term
- Model C:
  - enhanced hybrid = residual + boundary-aware + source-aware terms
- Model C ensemble:
  - uncertainty-aware conservative or optimistic ranking on the benchmark-facing target set

The baseline surrogate path is still retained separately so the best reevaluated candidates from Models A, B, and C can be compared directly.

## Commands

Run the current hybrid inverse-design demo:

```bash
.venv/bin/python examples/ai/scripts/run_hybrid_inverse_design.py --config examples/ai/configs/slab_hybrid_inverse_design_demo.json --build-dir ./build
```

Run the enhanced hybrid inverse-design demo:

```bash
.venv/bin/python examples/ai/scripts/run_hybrid_inverse_design.py --config examples/ai/configs/slab_hybrid_inverse_design_enhanced.json --build-dir ./build
```

Run the baseline vs Model B vs Model C comparison:

```bash
.venv/bin/python examples/ai/scripts/run_hybrid_inverse_design_comparison.py --config examples/ai/configs/slab_hybrid_inverse_design_comparison.json --build-dir ./build
```

Run the uncertainty-aware Model C screening workflow:

```bash
.venv/bin/python examples/ai/scripts/run_uncertainty_inverse_design.py --config examples/ai/configs/slab_uncertainty_inverse_design.json --build-dir ./build
```

## Workflow

For each model:

1. load the trained checkpoint or ensemble manifest
2. evaluate a dense slab parameter grid at a chosen wavelength
3. score candidates against requested scalar targets
4. rerun the top `k` candidates with the direct Neon solver
5. compare predicted and direct metrics
6. rank the reevaluated candidates by direct objective

This keeps the direct solver as the decisive step.

## Current comparison snapshot

From `output/ai/slab_inverse_design_comparison/best_candidate_comparison.csv`:

- Model A best directly reevaluated objective:
  - `0.4732`
- Model B best directly reevaluated objective:
  - `0.1653`
- Model C best directly reevaluated objective:
  - `0.4238`

For the current shipped slab target:

- Model B produced the best directly reevaluated candidate
- Model C did not beat Model B on this design objective

That is important because it shows that better held-out scalar accuracy does not automatically imply a better screening objective for a particular inverse-design target.

The newer uncertainty-aware Model C comparison answers a different question: whether ensemble-based conservative ranking is better than single-model ranking for the same Model C target.

From `output/ai/slab_uncertainty_inverse_design/uncertainty_inverse_design_summary.json`:

- conservative ensemble ranking best direct objective:
  - `0.5364`
- single Model C ranking best direct objective:
  - `0.5462`

So the conservative ensemble ranking improved the best directly reevaluated candidate slightly on that benchmark-target scan.

## Reading the outputs

Inspect:

- `screening_candidates.csv`
- `reevaluated_candidates.csv`
- `inverse_design_summary.json`
- `objective_landscape.png`
- `output/ai/slab_inverse_design_comparison/best_candidate_comparison.csv`
- `output/ai/slab_inverse_design_comparison/comparison_summary.json`
- `output/ai/slab_uncertainty_inverse_design/uncertainty_inverse_design_summary.json`

The reevaluated outputs are the decisive ones. Use the `direct_*` columns and `direct_objective` when deciding whether a candidate is actually useful.

## Why keep the hybrid path at all

The hybrid inverse-design path still answers a narrow research question:

- can a reduced PDE-informed surrogate be useful inside a screening loop, even if it is not uniformly best on all scalar metrics?

The current answer is:

- sometimes, yes
- but the result is target-specific and benchmark-specific

## Current limitations

- scalar-objective screening only
- dense-grid search only
- no claim of mature optimizer behavior
- direct solver reevaluation remains mandatory
- current Model C improvements still do not automatically transfer to better inverse-design ranking for every target
- ensemble uncertainty is a useful ranking heuristic here, not a guarantee
