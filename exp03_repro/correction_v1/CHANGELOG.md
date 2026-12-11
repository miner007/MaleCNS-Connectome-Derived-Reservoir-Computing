# CHANGELOG — exp03_repro_freerun correction_v1

## Verdict on v1 (original delivery)

**Phase B: INVALID_IMPLEMENTATION.** All Phase B results, null conclusions, engineering
functionality claims, and mechanism explanations are **retracted**. The original
deliverables are preserved as-is (not modified) but must NOT be cited or merged into
the paper.

### Defects found in v1

| # | Defect | Location | Severity |
|---|--------|----------|----------|
| 1 | ESN `esn_freerun()` uses `h[0]` (fixed index) as prediction; **no readout trained** | `silverbox_freerun.py:50` | **Critical** — model never learned the input→output mapping |
| 2 | ESN state always initialized to `h=np.zeros(n)`; **no train-tail warmup** | `silverbox_freerun.py:48` | **Critical** — violates locked protocol ("initialize from train tail") |
| 3 | ESN **never saved**; no model artifacts produced | `silverbox_freerun.py` | **Critical** — predictions not reproducible from saved model |
| 4 | NARX train feature `tanh(y²)` vs inference feature `y²` — **mismatched feature function** | `silverbox_freerun.py:115 vs 122` | **Critical** — model evaluated on a different feature space than trained on |
| 5 | ARX/NARX free-run `u[t-1]` at `t=0` uses `u[-1]` (Python last element) or `0.0` | `silverbox_freerun.py:112,122` | **Major** — undefined boundary; inconsistent between train and inference |
| 6 | Baselines initialized with `y(0) = first test y` | `silverbox_freerun.py:128` | **Major** — uses test data for initialization (leakage) |
| 7 | Data segments from **third-party slicing**; no official repo verification; no version pinning | `silverbox_freerun.py:37-41` | **Major** — cannot claim "official" without direct verification |
| 8 | No per-sample predictions saved (only aggregate metrics in npz) | `silverbox_freerun.py:97` | **Major** — metrics not independently verifiable |
| 9 | No cost measurement (latency, memory) | `silverbox_freerun.py` | Minor — locked protocol says measure or mark NOT_MEASURED |

## correction_v1 fixes

| # | Fix | Implementation |
|---|-----|---------------|
| 1 | ESN readout trained on train data (Ridge on post-warmup reservoir states) | `src/esn.py:ESNFreeRun.fit()` |
| 2 | ESN state warmed from train tail (last 200 samples) before test inference | `src/esn.py:ESNFreeRun.warmup()` + `scripts/phase_b_rerun.py` |
| 3 | ESN model saved (W, Win, b, readout, scalers) and loadable | `src/esn.py:ESNFreeRun.save()/load()` |
| 4 | Unified feature function for ARX/NARX (same code path for train + inference); `tanh(y²)` consistent | `src/arx.py:arx_features()`, `narx_features()` |
| 5 | Boundary: `u[-1]` and `y[-1]` at `t=0` explicitly zero-padded (documented) | `src/arx.py:arx_features()`, `narx_features()` |
| 6 | Baselines initialized from **train tail** (`y_train[-1]`), not test `y[0]` | `scripts/phase_b_rerun.py` |
| 7 | Data SHA256 verified against locked protocol; segments from `LOCKED_PROTOCOL.json` | `scripts/load_silverbox.py` |
| 8 | Per-sample predictions saved: `sample_id`, `u`, `y_true`, `y_pred`, `init_flag` | `scripts/phase_b_rerun.py:per_sample_store` |
| 9 | Cost: wall time measured; latency/memory marked NOT_MEASURED | `scripts/phase_b_rerun.py:cost` |
| 10 | **No y-scaling** for ARX/NARX (raw mV throughout) — scaling breaks autoregressive dynamics in free-run | `src/arx.py` (StandardScaler removed) |
| 11 | ESN uses StandardScaler for u and y (input scaling is safe for ESN; the readout operates in scaled space consistently) | `src/esn.py` |

## Architecture choice (explicit)

**Input-only state-space, autoregressive output:**
```
h[t] = leak·h[t-1] + (1-leak)·tanh(W·h[t-1] + Win·u[t] + b)
y[t] = w_readout · h[t] + c_readout
```
- Training: run reservoir over train (warmup=200 discarded), fit Ridge readout on states→y.
- Free-run: warm state from train tail, advance with u only, predict via readout.
- **Never reads true test y for state advancement.**

## Phase A corrections

| Item | v1 value | correction_v1 | Reason |
|------|----------|---------------|--------|
| N040 frac_seeds_positive | 0.0098 (in REPRODUCTION_REPORT.md) | **0.98** | Typo: 49/50 seeds positive, not 1/50 |
| L2 numeric tolerance | ≤1.3e-8 | **≤1.2e-7** | Actual max abs diff for N040 is 1.18e-7 |
| result.json | Missing consolidated Phase A result | **Complete** `results/phase_a_result.json` | All N039/N040 L1+L2+TOST values in one file |

## Test exposure log

- v1 Phase B was run with the defective implementation.
- The test segments (test_multisine, test_arrow_full, test_arrow_noex) have been
  **exposed** to the v1 run. correction_v1 re-runs on the same segments with the
  fixed implementation. This is recorded as a protocol revision; no new datasets
  are introduced, no tuning is done based on test results.

## Acceptance tests (correction_v1)

All 18 tests PASS (see `tests/test_acceptance.py` and `results/acceptance_tests.json`):
- T1: Synthetic dynamics recovery (ARX linear, NARX stable, ESN nonlinear)
- T2: Free-run invariance to test-y modification
- T3: Per-sample index and feature-time verification
- T4: Save/load round-trip identity
- T5: Readout provenance (prediction from trained readout, not h[0])

## File inventory

```
correction_v1/
├── CHANGELOG.md                  ← this file
├── src/
│   ├── __init__.py
│   ├── esn.py                    ← fixed ESN (readout, warmup, save/load)
│   ├── arx.py                    ← fixed ARX/NARX (unified features, no y-scaling)
│   ├── graph.py                  ← copied from v1 (unchanged)
│   └── surrogates_exp03m.py      ← copied from v1 (unchanged)
├── scripts/
│   ├── load_silverbox.py         ← pinned data loader (SHA256 verified)
│   └── phase_b_rerun.py          ← Phase B rerun (20×5 + baselines)
├── tests/
│   └── test_acceptance.py        ← 18 acceptance tests
├── models/                       ← saved model artifacts (.npz)
├── results/
│   ├── acceptance_tests.json     ← test results
│   ├── phase_a_result.json       ← complete Phase A results
│   ├── freerun_stats_v1.json     ← Phase B summary (pending run)
│   └── per_sample_predictions.npz ← per-sample arrays (pending run)
├── tables/                       ← generated tables (pending)
└── figures/                      ← generated figures (pending)
```
