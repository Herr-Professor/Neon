# Ceviche cross-check: diagnosis (2026-11-15)

## Verdict

The failing Ceviche comparison (stored: normalized field MAE 1.12, field-magnitude
correlation 0.874) was caused by the **comparison setup, not the Neon solver**.
With the setup fixed, Neon and ceviche `fdfd_ez` agree to **relative L2 = 2.4e-3**
in the shared interior (gate: <= 5%, protocol §1 item 6 style), and to **1e-5**
when both PMLs are made effectively reflectionless. Fixed script:
`tests/python/ceviche_comparison.py` (PASS, exit 0).

## Root causes (in order of impact)

1. **The metric could not pass even for identical physics.** The legacy metric
   compared RMS-normalized complex fields over the *whole grid*, including both PMLs
   and Neon's Dirichlet ring, without reconciling conventions:
   - Neon: `e^{-iωt}`, `(∇² + k0²ε)E = f`, PML stretch `1 + i·s_max·η^p`.
   - ceviche `fdfd_ez`: `e^{+iωt}` (stretch `1 − iσ/(ωε0)`), `(∇² + k0²ε)E = −iωμ0 J`.
   The two fields are related by `E_neon = conj(E_cev) / (iωμ0)` when `J = conj(f)`;
   the legacy script neither conjugated nor removed the `−iωμ0` factor, so the complex
   MAE stays ≈ 1 regardless of agreement. Inside the PMLs the fields legitimately
   differ (different stretch profiles). Proof: in the 32-cell/stretch-8 run below the
   interior fields agree to 1e-5, yet the legacy metric still reports MAE 0.999 and
   correlation 0.986.
2. **Source inside the PML.** Case A puts the line source at `x_index = 10`, inside the
   16-cell x-PML. A source in a stretched region radiates with an amplitude/phase set by
   the local complex stretch, which differs between the two PML parameterizations. With
   an otherwise adequate PML (16 cells, stretch 6) this alone gives a complex scale error
   of |α| = 0.525, arg α = −51° (rel L2 1.50 with the analytic map); moving the source to
   `x = 24` restores |α| = 1.002, arg α = −0.1°.
3. **Weak Neon PML in case A.** 16 cells, `max_stretch = 2`, cubic profile: continuum
   reflection `exp(−2k0∫σ) = exp(−2·9.67·0.08) ≈ 0.21` in amplitude, so the case-A
   interior contains a ~20% standing-wave component that ceviche's much stronger PML
   (`lnR = −30`) does not produce. Even with the source outside the PML this leaves
   rel L2 0.27 / interior |E| correlation 0.835.

Grid alignment/staircasing (suspect 4) is irrelevant here (homogeneous medium, no
structures). The `[y, x]` vs ceviche `(x, y)` axis labelling is harmless for an
isotropic medium with equal PML thickness on both axes.

## Evidence (ablation)

Neon `build_release/neon_run` vs ceviche 0.1.3, same 5-point grid, interior =
PML + 1 cell excluded on all sides. "rel L2 (map)" uses the analytic normalization
map with no fitted parameter; "rel L2 (fit)" allows one best complex scale.
Larger PMLs pad the grid so the absorber-free interior stays the same size.

| Neon PML (cells / stretch) | source x | rel L2 (map) | rel L2 (fit) | fit α (|α|, arg) | interior \|E\| corr | legacy MAE / corr |
|---|---|---|---|---|---|---|
| 16 / 2 (shipped case A) | 10 (in PML) | 1.72 | 0.253 | 0.586, −76° | 0.727 | 1.12\* / 0.874 |
| 16 / 2 | 24 | 0.270 | 0.204 | 1.149, +7.7° | 0.835 | 1.08 / 0.906 |
| 16 / 6 | 10 (in PML) | 1.50 | 0.048 | 0.525, −51° | 0.995 | 1.15 / 0.939 |
| 16 / 6 | 24 | 2.26e-2 | 2.24e-2 | 1.002, −0.1° | 0.999 | 1.12 / 0.946 |
| **24 / 6 (new gate)** | **32** | **2.40e-3** | 2.34e-3 | 1.000, −0.01° | 0.99999 | 1.04 / 0.964 |
| 32 / 8 | 40 | 1e-5 | 1e-5 | 1.000, −0.0002° | 1.0 | 1.00 / 0.986 |
| 32 / 12 | 40 | < 1e-5 | < 1e-5 | 1.000 | 1.0 | 0.97 / 0.995 |

\* Running the unmodified legacy script reproduces the stored values exactly
(MAE 1.119945, corr 0.873678); other legacy-MAE entries use `J = conj(f)` and differ
slightly for that reason only. The rel-L2 decrease tracks the continuum PML reflection
(`≈ 0.21, 9.7e-3, 9.5e-4, 4e-6` for the four PML settings), i.e. the residual is Neon's
PML reflection, and the converged agreement (1e-5) shows the discrete interior operators
are the same.

## What the fixed script does

- Builds a cross-check config from case A: grid padded by 8 cells per side, PML
  24 cells / stretch 6, source at `x = 32` (outside the PML), same aperture and
  interior extent.
- Runs Neon (default `build/neon_run`, executed only; `--neon-binary` to override),
  solves ceviche with `J = conj(f)`, maps `E = conj(E_cev)/(iωμ0)`.
- Gates on interior relative L2 ≤ 5% with no fitted scale; exits 1 on FAIL.
- Also reports the shipped case-A config as a non-gating diagnostic plus the legacy
  whole-grid metric for continuity with the audit record.
- Writes `output/validation/ceviche_comparison{.png,_summary.json}` (new schema) and
  the Neon runs under `output/validation/ceviche_crosscheck/`.

Result on this machine (both `build/neon_run` and `build_release/neon_run`; `build/`
binary hash unchanged): crosscheck rel L2 2.399e-3, interior |E| corr 0.999986 → PASS.

## Implications / follow-ups (not done here)

- `paper/known_issues.md` item 3 can be marked resolved with this evidence; the
  `paper/results_registry.csv` / `paper/experiment_manifest.json` ceviche rows refer to
  the old metric names and need updating (left untouched per task rules; the preserved
  audit copy in `paper/audit_preserved/` remains the historical record).
- The shipped example configs (cases A–D: PML 16–18 cells, stretch 2.0–2.4, source at
  x = 10–12) all place the source inside a weak PML (known issue 2). The NeonBench base
  configs do not (sources at x ≥ 24 outside 16–80-cell PMLs, stretch 3–4), so this
  diagnosis does not by itself implicate the benchmark data.
- The cross-check covers homogeneous propagation only; it validates the operator,
  source and PML conventions, not structure rasterization.
