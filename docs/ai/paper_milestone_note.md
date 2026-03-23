# Paper-Style Milestone Note

## What changed

This milestone added four connected pieces to the slab benchmark stack:

1. benchmark-facing slab normalization for the current scalar normal-incidence slab family
2. deep-ensemble predictive uncertainty
3. solver-as-oracle active learning with passive-vs-active comparisons
4. uncertainty-aware inverse-design screening

## Supported conclusions

### 1. The slab benchmark-facing normalization improved the current TMM comparison

On the shipped slab sweep:

- legacy proxy normalization:
  - mean `|delta_T| = 0.2279`
  - mean `|delta_R| = 0.0662`
- benchmark-facing normalization:
  - mean `|delta_T| = 0.0489`
  - mean `|delta_R| = 0.0489`

So the current slab benchmark is now cleaner to interpret, even though this is still not a general flux-normalization result.

### 2. Deep ensembles provide useful spread signals but not calibrated certainty

The shipped ensemble evaluations show:

- average predictive spread increases on the OOD probe
- uncertainty-error correlation is mixed

So the current ensemble layer is useful as a heuristic ranking signal, not as a confidence guarantee.

### 3. Active learning helps held-out test MAE a little at low budget, but not the current OOD probe

In the shipped reduced-budget comparison:

- Models A, B, and C all improved held-out test MAE after uncertainty-guided acquisition
- Models A, B, and C all failed to improve the shipped OOD probe under the same setting

That means the current active-learning answer is not “yes, uniformly,” but rather:

- some in-domain data-efficiency gain
- no demonstrated OOD gain yet

### 4. The current hybrid physics terms do not clearly change the active-learning answer

Model C gained only about `0.0003` more test MAE improvement from active learning than Model B in the shipped reduced-budget comparison.

That is effectively neutral on the current benchmark.

### 5. Uncertainty-aware inverse-design ranking helps a little on the shipped Model C target

The conservative ensemble ranking improved the best directly reevaluated objective from `0.5462` to `0.5364` relative to single-model Model C ranking on the shipped benchmark-target scan.

That is a useful screening result, but still a modest one.

## Unsupported conclusions

The current benchmark does not support claims that:

- ensemble uncertainty is calibrated
- active learning improves OOD behavior
- the physics-informed losses strongly amplify active learning
- benchmark-facing normalization solves general power normalization
- uncertainty-aware ranking removes the need for direct solver reevaluation

## Practical interpretation

Neon is now a stronger ML-for-science benchmark platform because it can compare:

- legacy versus benchmark-facing targets
- single models versus ensembles
- passive versus active acquisition
- uncertainty-blind versus uncertainty-aware screening

But the codebase still says something scientifically modest:

- direct simulation remains the reference
- uncertainty helps as a diagnostic, not as a guarantee
- active learning is promising but unresolved on this slab benchmark
