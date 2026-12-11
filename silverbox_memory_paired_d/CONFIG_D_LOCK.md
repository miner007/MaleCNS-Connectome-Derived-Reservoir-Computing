# CONFIG D LOCK — Paired Input Mapping Correction

**Status:** LOCKED (before any Config D results are viewed)
**Date:** 2026-11-03
**Base:** Config C (silverbox_memory_followup), preserved unchanged

## What Changes from Config C

**Single correction: shared Win/b per seed across all 21 graphs.**

In Config C, `retrofit_h3.py` and `run_followup.py` draw Win and b from the RNG
*separately for each graph within a seed* (MaleCNS first, then 20 surrogates
sequentially). This means the 21 graphs in a given seed do NOT share the same
input mapping — violating the original protocol requirement of "each seed shares
a reasonably alignable input mapping across graphs."

Config D corrects this: **one Win (2048×1) and one b (2048,) are drawn per seed
and shared by all 21 graphs.** The RNG call is:
```
rng = np.random.default_rng(seed)
Win = rng.normal(0, 0.5, (2048, 1))   # single draw
b   = rng.normal(0, 0.01, 2048)        # single draw
```
This is independent of graph ordering and checkpoint state.

## What Stays Identical to Config C

| Element | Value |
|---------|-------|
| Data | silverbox_snls.npz (SHA dadc6775...) |
| Preprocessing | detrend + V→mV; scaler from seed-7 MaleCNS checkpoint |
| Segments | train [40650:105711], test_multisine [105711:127399] |
| n_init trim | 50 |
| Warmup | 200 |
| Graphs | MaleCNS 2048 (d1feaeb8) + 20 surrogates (7000–7019), sr=0.9 |
| Graph cache | /home/user/silverbox_memory_test/results/graph_cache/ |
| Leak | 0.5 |
| Readout | Ridge(α=1.0), fitted on H[200:] → y[200:] |
| Seeds | 0–9 (10) |
| Lags K | 29 lags (from LAG_SELECTION.csv, SHA fc13791b...) |
| Pairs | 500 (from MATCHED_PAIRS.csv, SHA 915a658b...) |

## Config D Rules

1. **Win/b generation:** One `default_rng(seed)` → one Win draw → one b draw.
   Saved as NPZ with SHA256. All 21 graphs in that seed use the identical arrays.
   Generation is independent of graph iteration order and checkpoint state.

2. **Checkpoint:** Config D uses its own checkpoint file
   (`results/config_d_checkpoint.json`). Resume is permitted only if:
   - CONFIG_D_LOCK hash matches
   - run_config_d.py hash matches
   - All 21 graph matrices hash-match the cache
   - The saved Win/b for that seed hash-matches regeneration
   Each (seed, graph) combo is written atomically (write to temp, rename).

3. **H1 scoring index:** For lag k, valid test indices require `t >= max(50, k)`.
   No cross-segment history. Train fit uses `t >= k` (warmup 200 already applied
   to states, but the u_{t-k} target requires t >= k).

4. **H1 nonlinear sensitivity:** A polynomial (degree 3) basis of u_t is used as
   the flexible baseline. The comparison is:
   - Poly baseline: [1, u_t, u_t², u_t³] → u_{t-k}
   - Poly + state: [1, u_t, u_t², u_t³, h_t] → u_{t-k}
   All fitted on train, evaluated on test. Ridge α=1.0.
   This checks whether the linear H1 gain is an artifact of a too-weak baseline.

5. **H2:** 500 pairs, all must be valid (a, b < n_test). Per-graph pair-error
   RMSE in mV. ΔH2 = MaleCNS − mean(20 surrogates).

6. **H3:** n_init=50 trim. Per-graph full-segment RMSE in mV.
   ΔH3 = MaleCNS − mean(20 surrogates).

7. **Aggregation:** Per seed: compute per-graph metrics first, then
   Δ = MaleCNS − arithmetic mean of 20 surrogates. Do NOT average predictions
   before computing metrics.

8. **Statistics:** Seed-level 95% CI via paired bootstrap (B=2000, rng seed
   20261103). Exact two-sided sign test (10/10 same direction → p = 2×0.5^10
   = 0.001953). One-sided p reported ONLY if the protocol pre-registered it
   (it did not; the original PROTOCOL_LOCK does not specify a one-sided test).

9. **Percentages:** Any percentage must state its denominator explicitly.
   "98% gain" = 100 × (MSE_base − MSE_state) / MSE_base, where MSE_base is the
   u_t-only probe MSE in variance units of the scaled input.

10. **C→D attribution:** Config D corrects BOTH the Win/b pairing AND the H1
    scoring start index (t >= max(50,k) vs Config C's t >= k). The H1 difference
    between C and D therefore conflates the Win/b correction with the scoring
    index correction. Do NOT attribute all H1 change to Win/b alone.

## Verification Protocol (before full batch)

Three paths for seed 7, MaleCNS + surr_7000 + surr_7001:
- **Path A:** Fresh directory, normal order
- **Path B:** Fresh directory, reversed graph order
- **Path C:** Interrupt after 1 combo, resume

All three must produce:
- Identical Win/b SHA256 for seed 7
- Per-combo predictions matching to ≤ 1e-10 absolute (float64)
- H1/H2/H3 metrics matching to ≤ 1e-6 absolute

If any path fails: fix, re-verify, then proceed. Full batch launch depends
solely on technical check passage, NOT on effect direction.

## Pre-locked tolerance

- Win/b hash: exact match (SHA256)
- y_pred: max |Δ| ≤ 1e-10 (float64 deterministic)
- H1 MSE: max |Δ| ≤ 1e-6
- H2/H3 RMSE: max |Δ| ≤ 1e-6
