# Active Learning Notes

## Scope

Neon now includes a solver-as-oracle active-learning loop for the slab benchmark.

The current workflow:

- starts from a small labeled design subset
- trains a surrogate ensemble on that labeled set
- scores the remaining train-design pool
- acquires more designs either randomly or by uncertainty
- reruns those designs with the direct Neon solver
- retrains and compares held-out performance under matched labeling budgets

## Data discipline

The active-learning loop respects the existing split rules:

- `design_id` grouping is preserved
- all wavelengths for a design stay together
- validation and test splits remain fixed
- only train designs are acquired
- acquired labels come from direct Neon reruns

## Commands

Standalone Model C active learning:

```bash
.venv/bin/python examples/ai/scripts/run_active_learning.py --config examples/ai/configs/slab_active_learning_model_c.json --build-dir ./build
```

Reduced-budget passive-vs-active A/B/C comparison:

```bash
.venv/bin/python examples/ai/scripts/run_passive_vs_active_study.py --config examples/ai/configs/slab_passive_vs_active_abc.json --build-dir ./build
```

## Shipped study budget

The current saved comparison is intentionally modest:

- one selection seed
- 4 initial labeled train designs
- one acquisition round of 2 additional designs
- 3-member ensembles inside the acquisition loop

This is enough to test the workflow and answer a first benchmark question without implying a broad final conclusion.

## Current reduced-budget comparison

From the saved run summaries under `output/ai/slab_passive_vs_active_abc`:

| Model | Policy | 4 designs test MAE | 6 designs test MAE | 4 designs OOD MAE | 6 designs OOD MAE |
| ----- | ------ | ------------------ | ------------------ | ----------------- | ----------------- |
| Model A | random | 0.1329 | 0.1330 | 0.1289 | 0.1249 |
| Model A | uncertainty | 0.1329 | 0.1273 | 0.1289 | 0.1320 |
| Model B | random | 0.1370 | 0.1374 | 0.1305 | 0.1293 |
| Model B | uncertainty | 0.1370 | 0.1300 | 0.1305 | 0.1440 |
| Model C | random | 0.1367 | 0.1388 | 0.1267 | 0.1300 |
| Model C | uncertainty | 0.1367 | 0.1308 | 0.1267 | 0.1362 |

## What the current numbers support

On this reduced-budget single-seed study:

- uncertainty-guided acquisition improved held-out test MAE for Models A, B, and C once the budget rose from 4 to 6 labeled train designs
- none of the three models improved the shipped OOD probe under the same budget increase
- average active-vs-passive test gain was:
  - Model A: `+0.0028`
  - Model B: `+0.0037`
  - Model C: `+0.0040`
- average active-vs-passive OOD gain was:
  - Model A: `-0.0036`
  - Model B: `-0.0074`
  - Model C: `-0.0031`

## Physics interaction

The current reduced-budget physics-interaction signal is effectively neutral.

- Model B average test gain from active learning: `+0.0037`
- Model C average test gain from active learning: `+0.0040`
- delta `(Model C gain - Model B gain)`: about `+0.0003`

That is too small to support a stronger claim that the current physics-informed losses materially improve active-learning efficiency on this benchmark.

## What remains uncertain

- whether the same test-side gains persist across more seeds
- whether larger budgets change the OOD result
- whether stronger uncertainty ranking needs better calibration or diversity-aware acquisition
- whether the current hybrid physics terms become more useful inside active learning at larger scales
