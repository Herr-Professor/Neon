# Neon Baseline Audit (Phase 0)

Date: 2026-08-09
Auditor environment: macOS (darwin), Apple Clang 21.0.0, CMake 4.2.3, Python 3.14.3
Build: `build_audit/` (fresh Release build; existing `build/` untouched)
Audit configs: `configs/audit_v1/` (path-rewritten clones of `examples/ai/configs/`)
Audit outputs: `output/audit_v1/` (stored artifacts in `output/ai/` and `output/validation/` preserved)

## 1. Environment

| Component | Version |
|---|---|
| C++ compiler | Apple Clang 21.0.0 (clang-2100.1.1.101) |
| CMake | 4.2.3 |
| Python | 3.14.3 (`.venv`) |
| numpy | 2.4.3 |
| torch | 2.10.0 (CPU) |
| matplotlib | 3.10.8 |
| scipy | 1.17.1 |
| ceviche | 0.1.3 |
| scikit-learn | 1.9.0 (installed during audit for later phases) |
| h5py | 3.16.0 (installed during audit for later phases) |
| Eigen | 3.4.0 (FetchContent) |
| Catch2 | 3.5.4 (FetchContent) |

## 2. Git state at audit start

- Branch `main`, no commits created or modified during the audit.
- Tracked history: `accab50` (initial commit), `1dabdb1` (next commit).
- Untracked at start: only `.DS_Store` files.
- `output/` is gitignored; selected artifacts are whitelisted via `.gitignore` but are NOT tracked in git (verified: `git ls-files output/` is empty). All stored results exist only as working-tree files.

## 3. Build and native tests

- Clean configure+build in `build_audit/` (Release): success, no warnings reported.
- `ctest --test-dir build_audit --output-on-failure`: **12/12 passed** in 37.35 s (8 C++ cases + 4 Python smoke tests).
  - Note: an earlier Aug 9 run (before this audit) had `neon_hybrid_pipeline_smoke` FAIL due to an unwritable `~/.matplotlib` directory; setting `MPLCONFIGDIR` resolves it. This was environmental, not a code defect.

## 4. Python smoke tests (individual, with MPLCONFIGDIR set)

| Test | Status | Notes |
|---|---|---|
| `test_ai_pipeline_smoke.py` | PASS (9.6 s) | via ctest #9 |
| `test_hybrid_pipeline_smoke.py` | PASS (10.9 s) | via ctest #10 |
| `test_ensemble_active_learning_smoke.py` | PASS (15.6 s) | via ctest #11 |
| `test_validation_workflows_smoke.py` | PASS (1.2 s) | via ctest #12 |

## 5. Headline-result reproduction

All reproductions used the original configs cloned to `configs/audit_v1/` with outputs redirected to `output/audit_v1/`. The pipeline is deterministic (fixed seeds); every number reproduced to machine precision.

| Claim | Stored | Reproduced | Status |
|---|---|---|---|
| PML vs sponge (7 scenarios, `pml_validation_summary.csv`) | e.g. PML left ratio 0.010855 vs sponge 0.177232 | identical | EXACT |
| TMM legacy normalization mean \|ΔT\| / \|ΔR\| | 0.227910 / 0.066239, FAIL | identical | EXACT |
| TMM benchmark-facing mean \|ΔT\| / \|ΔR\| | 0.048891 / 0.048891, PASS | identical | EXACT |
| Ceviche normalized field MAE / corr | 1.119945 / 0.873678, FAIL | identical | EXACT |
| OOD degradation ID vs OOD overall MAE | 0.154763 vs 0.198911, MILD | identical | EXACT |
| Model A test / OOD MAE | 0.154763 / 0.262664 | identical | EXACT |
| Model B test / OOD MAE | 0.161593 / 0.280218 | identical | EXACT |
| Model C test / OOD MAE | 0.152214 / 0.265280 | identical | EXACT |
| Enhanced study full-model table | 5 rows | identical (paths only differ) | EXACT |
| Enhanced study reduced-data summary | 18 rows | identical | EXACT |
| Ensemble A test / OOD MAE | 0.112318 / 0.117218 | identical | EXACT |
| Ensemble C test / OOD MAE | 0.115480 / 0.129268 | identical | EXACT |
| Passive vs active study gains | A +0.002843, B +0.003739, C +0.004000 test | identical | EXACT |
| Active-learning Model C rounds | test 0.136726 → 0.130755 | identical | EXACT |
| Inverse-design comparison (A/B/C direct obj) | 0.4732 / 0.1653 / 0.4238 | identical | EXACT |
| Uncertainty-aware inverse design | ensemble best direct 0.536376 | identical | EXACT |

### Protocol-deviation incidents (recorded honestly)

1. **`output/ai/slab_hybrid_eval` and `output/ai/slab_hybrid_enhanced_eval` were transiently overwritten** by an audit eval run whose config's `output_directory` was not rewritten to the audit path. The original values had been captured (transcript + README + blog snapshot). The directories were regenerated with the identical deterministic pipeline (training reproduced bit-identically) and verified byte-for-byte against the captured values. Incident documented in `paper/known_issues.md`.
2. **A background enhanced-study run was started with the original (non-audit) config and killed before writing**; it did not modify stored artifacts (timestamps verified). The audit config was then used.

## 6. Claim-to-artifact mapping

| Claim source | Backing artifact | Verdict |
|---|---|---|
| README "Current status: 12/12 tests passed" | ctest run | TRUE (also TRUE today) |
| README TMM numbers | `output/validation/tmm_comparison_summary.csv` | TRUE |
| README ceviche numbers | `output/validation/ceviche_comparison_summary.json` | TRUE |
| README OOD numbers | `output/validation/ood_degradation_summary.csv` | TRUE |
| README A/B/C and ensemble numbers | `output/ai/*/evaluation_summary.json`, `study_summary.json` | TRUE |
| README "inverse design ... C > A > B" | `comparison_summary.json` | AMBIGUOUS: stored direct objectives are A 0.4732, B 0.1653, C 0.4238. As a *lower-is-better objective error*, B is best. The stored prose ordering "C > A > B" does not follow from the numbers as recorded. Marked as a claim to re-derive/rewrite in the paper. |
| README "ensemble spread is not a calibrated uncertainty guarantee" | ensemble eval summaries (weak/mixed uncertainty–error correlation) | TRUE, consistent |

## 7. Known scientific and software risks (at end of Phase 0)

1. **Observables are closure-normalized proxies.** `benchmark_normalized_transmission + benchmark_normalized_reflection ≡ 1` by construction. This is not a physically derived power balance; it absorbs calibration errors. The legacy reference-normalized proxy disagrees with TMM by 23%.
2. **Source normalization is arbitrary and the source column sits inside the PML** in all shipped configs (e.g. `x_index=10` with 16 PML cells), so the excitation is complex-stretched and not a clean plane wave.
3. **Ceviche comparison FAILS** (correlation 0.874, MAE 1.12 after RMS normalization). Undiagnosed in detail; likely mismatched source geometry/normalization (Neon finite-aperture beam vs ceviche full-height injection) and/or PML differences.
4. **No convergence studies** (grid refinement, domain size, monitor stability, PML sweeps) exist.
5. **No manufactured-solution tests** exist.
6. **PML validation is heuristic-ratio based**, not a measured reflected amplitude.
7. **Resonant cavity and circular inclusion have no independent reference.**
8. Datasets: 18 designs, single seed, no leakage-safe versioned benchmark; OOD is a single near-range probe; no OOD taxonomy.
9. Model ladder lacks operator baseline (FNO/DeepONet) and classical baselines (linear/RF/GP).
10. Uncertainty evaluation lacks calibration (coverage, calibration curves, risk–coverage, NLL/CRPS).
11. Active learning is single-seed, single-round, and acquisition is uncertainty-only.
12. Inverse design is dense-grid screening with a single objective; "C > A > B" claim is ambiguous as recorded.
13. All reported AI results are single-seed for full-data models (ensembles use 5 seeds).
14. `ai/` is a script-driven module tree without packaging (`pyproject.toml`), versioned config schemas, or a CLI; no backend abstraction.
15. Solver report hard-codes `iterations=1, estimated_error=0.0` for SparseLU.
16. The phase-advance unit test tolerance (1.0 rad/unit) is loose (~11% of k).

## 8. Gate 0 acceptance

- [x] The project builds (fresh clean build).
- [x] Tests and workflows have evidence-backed status (12/12; all headline claims reproduced exactly).
- [x] Existing claims are mapped to actual artifacts (Section 6).
- [x] Known scientific and software risks are listed (Section 7).
