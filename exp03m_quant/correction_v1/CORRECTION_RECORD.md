# CORRECTION_RECORD — Exp03m correction_v1 (one-time analysis correction)

**Date:** 2026-10-15. **Scope:** analysis-only correction of `analyze.py`/`train.py`
reporting errors. **No retraining, no re-tuning, no new datasets/seeds/surrogates/
bit-conditions, no regeneration of model predictions.** Original directory, models,
predictions, `LOCKED_PROTOCOL.json`, and original reports are PRESERVED untouched.
This correction reads `results/formal_predictions.npz` + `results/prepared.npz`
(trusted in-experiment artifacts only; no external pickles loaded).

All corrected numbers below are produced by `correction_v1/src/analyze_corrected.py`
from a single corrected data source (`results/corrected_summary.json`); no figure or
report hand-copies numbers.

## Errors found and corrections applied

### C1 — H1 primary table mixed horizons (CONFIRMED BUG)
`analyze.py` computed `prim = df[df['bits']=='q8']` then `groupby('name')[['mae','rmse']].mean()`,
which averaged **H1+H5+H10 together** (the `horizon` column was never filtered). The
"H1" table was actually a 3-horizon mean.
**Fix:** primary table filters `bits=q8 AND horizon=1`; H1/H5/H10 reported separately.
ESN method mean = **mean of per-seed MAE** (not MAE of averaged predictions).
Surrogates listed individually (3001/3002/3003) + a separately-marked pooled mean.
Degradation paired to the **same method+seed+horizon** unquantized result.
Recomputed H1 values match an independent recomputation from the saved predictions
to 12 digits (e.g. malecns H1 8-bit 0.002818974837; malecns−ridge +0.001534124884 V).

### C2 — Payload mis-scaled float64 (CONFIRMED BUG)
`train.py` used `int(np.ceil(n_te * (8 if b is None else b) / 8.0) * 2)`, counting
**float64 as 8 bits**. That made "8-bit = 100% of float64", "12-bit = 150% (more
expensive)", "4-bit = 50%", and an implied "64× compression".
**Fix (fixed theoretical definition):** `payload_bits = updates × channels × bits_per_value`;
per-channel contiguous tight packing with explicit byte-ceil. With 16,372 updates × 2 ch:
float64 **261,952 B** (16 B/update, 100%); 12-bit **49,116 B** (3 B/update, 18.75%);
8-bit **32,744 B** (2 B/update, **12.5%**); 4-bit **16,372 B** (1 B/update, 6.25%).
**8-bit is an 8× reduction (87.5% less), NOT 64×.**
**Retracted:** "only 4-bit saves payload", "12-bit more expensive than float64",
"8-bit same load as float64", "8-bit 64× compression".
**Labels:** this is a *theoretical tight-packed payload* (no physical packed byte stream
was emitted) — not "true bit packing". The source floating-point file's storage format is
neither the sensor's native ADC precision nor a real link format. **No energy is inferred
from payload.**

### C3 — Inverted Bonferroni significance logic (CONFIRMED BUG)
`analyze.py` set `significant_bonferroni = not ci_excludes_zero` (inverted).
**Fix (not a re-inverted boolean):** read the protocol's actual primary hypotheses.
- **M1** is a *descriptive per-method MAE table* — it is **not a comparison**, so it is not
  counted as a test (no fabricated "M1 vs X" contrast).
- The actual primary **comparisons** are **M2** (MaleCNS − pooled matched surrogate) and
  **M3** (MaleCNS − ridge_arx): **m = 2** actual primary tests.
- The protocol text stated a family of **3** ("M1 vs each of: surrogate-pooled, ridge").
  Because M1 is descriptive, only 2 comparisons exist. **The stricter /3 threshold is
  RETAINED conservatively** (a wider threshold would be used only to *increase* apparent
  significance; we do not do that). The discrepancy between stated (3) and actual (2) is
  documented here, not hidden.
- Report **ordinary 95% CI** and **Bonferroni-adjusted CI** (level `1 − 0.05/3 = 0.98333`)
  **separately**, each with its own zero-exclusion flag. No p-values are fabricated from
  the proportion of bootstrap replicates' sign, and no `p=0`/unsupported-precision tail
  probabilities are reported.
- **CI scope (stated explicitly):** "paired time-block bootstrap (L=11, B=2000, seed
  20261015) over the per-sample difference after averaging over the saved specified seeds
  and specified surrogate models." It does **not** cover seed or surrogate *regeneration*
  variability.
- **Source note:** the protocol's `uncertainty.method` text simultaneously says "test-segment
  target h1 ACF" and "computed from train/val dependency info before evaluation." These are
  not fully reconcilable from the record; the block length L=11 is retained as locked, and
  the provenance ambiguity is flagged honestly (not back-dated into a clean "pre-decision").

### C4 — Unfair persistence reference (CONFIRMED BUG)
Original `persistence` predicted `y(t+h)` from **`y(t)` (unquantized) — the same instant the
feature is formed** — a near-perfect reference (H1 MAE ≈ 0.00029 V, ~100× smaller than every
model) that did not respect the low-precision information constraint. It was also described
as "the dumbest baseline / theoretical lower bound."
**Fix:** original renamed **`persistence_unquantized_reference`** (kept, marked unfair /
non-matched-information). New **`persistence_matched_input`** = predict `y(t+h)` from the
**quantized `y_hat(t)`** produced by the *same train-only quantizer* (unquantized condition
uses raw `y(t)`; 12/8/4-bit use the reconstructed `y_hat(t)`), scored against the **unquantized**
target `y(t+h)` on identical sample ids. This is a deterministic recompute (no retraining).
H1 matched MAE: uq 0.02359249, 12-bit 0.02359316, 8-bit 0.02361207, 4-bit 0.02571186 V
(matches the provided reference to 12 digits). Old persistence contrasts retained but marked
non-matched; matched-input contrasts marked as this correction's analysis. **No longer called
a theoretical lower bound or "dumbest baseline."**

### C5 — Latency over-claimed
The latency measurement used **pre-built features** and, for each timed ESN step, started from a
**zero state**; it did **not** include quantization or history-feature construction. The per-arm
dict also **overwrote** same-named entries across seeds, so only the **last seed** is retained
per arm name (it is **not** a 5-seed mean).
**Fix (no new timing added):** re-label existing numbers as "**pre-built-feature local
update+readout micro-benchmark**" and note the last-seed-only retention. **Retracted:**
end-to-end streaming latency, deployment real-time margin, and "zero-latency persistence"
measured claims. Unmeasured items are set to **NOT_MEASURED** (`results/not_measured.json`).

### C6 — Fusion benefit over-claimed
No **Y-only vs U+Y** control comparison and no **isolated-reservoir causal** test were run in
this round. **Retracted:** "fusion + reservoir is proven beneficial."
**Supported statement:** "Models using U/Y history achieve the corresponding prediction results
in this configuration; the *incremental* benefit of fusion itself was not isolated."

## What is NOT changed / NOT claimed
- Model predictions, matrices, protocol, and original reports are untouched (read-only inputs).
- No claim that MaleCNS is worst in all conditions; no "MaleCNS = surrogate" (the M2 CI is
  ~2 µV wide and excludes 0 — that is a tiny *statistically* resolvable difference, **not**
  equivalence, and **not** engineering value); no "8-bit accuracy is acceptable"; no
  "4-bit is engineeringly unusable"; no "ridge+8-bit should be adopted."
- **APPLICATION_REQUIREMENT_UNSPECIFIED** → final adoption verdict remains **UNDETERMINED**.
- The supported research statement: "Reducing input precision changes the *relative* ranking of
  models; in this configuration MaleCNS's H1 quantization degradation exceeds ridge's, and no
  additional engineering benefit has been established."

## Reproducible command
```
cd /home/user/exp03m_quant/correction_v1
python3 src/analyze_corrected.py
```
(Reads `../results/formal_predictions.npz` + `../results/prepared.npz`; writes
`correction_v1/results/*` + `correction_v1/*.md` + `correction_v1/manifest.json`.)
