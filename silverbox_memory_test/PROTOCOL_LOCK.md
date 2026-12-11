# PROTOCOL LOCK — Silverbox Memory Test

**Status:** LOCKED (pre-registered subsequent analysis on existing data)
**Date:** 2026-11-03
**Note:** Researcher has seen prior test results. This is a "pre-locked subsequent analysis on existing data," NOT a new preregistration.

## Hypotheses

- **H1:** At the circuit-response-relevant lag, MaleCNS reservoir retains more decodable past-input information (linear probe) than surrogate reservoirs.
- **H2:** MaleCNS more accurately reconstructs the measured output-voltage difference between time points with similar current input but different input histories.
- **H3:** Under unified weight processing and paired initialization, MaleCNS has lower full-segment output-voltage RMSE.

H1+H2 together support the memory hypothesis. H3 is needed to explain the original performance gap.

## Data

- **Source:** `silverbox_snls.npz` (SHA256 in ASSET_REGISTER.csv)
- **Channels:** V1=input u(t) (V), V2=output y(t) (V), 131072 samples, 610.35 Hz
- **Preprocessing:** detrend (subtract overall mean) both channels; convert V→mV (×1000)
- **Segments (0-based, official):**
  - train: [40650:105711] (65061 samples)
  - test_multisine (PRIMARY): [105711:127399] (21688 samples)
  - test_arrow_full (SECONDARY): [100:40574] (40474 samples)
  - test_arrow_noex (SENSITIVITY, overlapping prefix): [100:32099] (31999 samples)

## Segment Rules

- Primary evaluation: **multisine**
- Arrow full: secondary analysis
- Arrow noex: sensitivity analysis (overlapping prefix with arrow_full)
- First 50 samples per segment excluded from scoring (official n_init=50)
- If a lag requires more history, all methods start uniformly from the valid index (no cross-segment values)
- Continuous time-block validation: block boundaries leave gap ≥ max lag

## Lag Selection (H1)

- Candidate lags: k = 1..50 (1/610.35 s to ~82 ms)
- Selection rule: On TRAIN data, compare block-out-of-sample MSE of "u_t only" vs "u_t + u_{t-k}" for predicting y_t
- A lag k is included in K if the gain (MSE decrease from adding u_{t-k}) exceeds 1% of the baseline MSE
- Block validation: contiguous blocks of 5000 samples, boundary gap ≥ max_lag
- K determined from TRAIN ONLY. Never from test.
- If no lag meets the criterion, report honestly; do not select from test.

## H1: Lag-Input Decoding

For each k ∈ K:
- **Baseline probe:** Ridge (α=1.0), input = [u_t], target = u_{t-k}
- **State probe:** Ridge (α=1.0), input = [u_t, h_t], target = u_{t-k}
- **memory_gain(k) = MSE(baseline) − MSE(state probe)** (on test indices)
- Positive gain → h_t provides additional history information beyond current input
- Aggregation: weighted average over K (weights = training MSE gain)
- Compare: MaleCNS mean gain vs surrogate ensemble mean gain
- **Sensitivity check:** more flexible u_t-only baseline (polynomial degree 3) to rule out weak-linear-baseline artifact
- Label: "linearly decodable history under this stimulus," NOT "general memory capacity"
- All probe fitting and standardization use TRAIN only

## H2: Matched-Pair Analysis

**Pairing program reads ONLY u, time indices, and locked rules. NEVER reads y or model predictions.**

Rules:
- |u_a − u_b| < τ_current (current voltage similarity tolerance)
- ‖u_window(a) − u_window(b)‖ > τ_history (history difference threshold)
- Windows [a-W, a] and [b-W, b] do NOT overlap
- Within the same primary analysis, each time point used at most once
- Fixed pair ordering; conflict resolution: greedy, first-come
- All models use the SAME pair IDs
- Save pair list + SHA256 BEFORE reading y or predictions

**Tolerances (pre-locked):**
- τ_current = 1 mV (≈ 0.1% of y_std ≈ 54 mV)
- W (history window) = 20 samples (≈ 33 ms)
- τ_history = 5 mV (RMS difference of history windows)

Per pair (a, b):
- measured_diff = y_a − y_b
- model_diff = ŷ_a − ŷ_b
- pair_error = model_diff − measured_diff

Primary metric: RMSE of pair errors (mV)
Also report: n_pairs, actual |u_a−u_b| distribution, history difference distribution, time coverage
If too few pairs: mark INSUFFICIENT_DATA, do NOT relax thresholds

## H3: Unified Voltage Reconstruction

- Same MaleCNS subgraph (hash d1feaeb8), fixed 20 surrogate graphs, paired seeds
- Unified weight transformation: log_compress → spectral_radius normalization to 0.9
- Verify actual processed matrices; record node order, nnz, weight summary, actual scaling
- If existing assets cannot support common rules, state what's missing
- Each seed: shared input mapping, initialization procedure, hyperparameters, scoring indices across all graphs
- Refit necessary output readout for new configuration
- Per seed: MaleCNS RMSE vs mean of 20 per-graph RMSEs → paired difference
- 20 graphs = fixed comparison set; statistical unit = seed
- Report per-graph and per-seed values

## Seeds

- Fixed: seeds 0–9 (10 seeds), includes seed 7
- Rationale: protocol default; no project-specific pre-assigned list found
- No adding/removing seeds based on results

## Replay Verification

- Seed 7 replay: h_t = state AFTER reading u_t → corresponds to y_t ✓
- 15/15 per-sample comparisons PASS (max_diff = 0.0)
- All preprocessing, warmup (200), init (train tail), and scoring rules verified

## Execution

1. Seed 7 end-to-end trial (technical check)
2. If PASS → fixed multi-seed run (seeds 0–9)
3. Estimate storage; stream h_t by model/segment (don't save all full states at once)
4. Report: paired effect sizes, per-seed results, uncertainty intervals
5. Intervals reflect: seed-to-seed variability (unit = seed)
6. Do NOT treat per-timepoint samples, 20 graphs, or overlapping Arrow segments as independent initializations

## Decision Rules

- H1+H2+H3 consistent AND cross-seed reproducible → "results support task-relevant input history as possible explanation"
- H3 reproducible, H1 no advantage → "weakens this linear memory explanation" ONLY if CI excludes pre-defined MDS
- H1 holds, H2 fails → "more history decodable; role in output reconstruction not established"
- H3 not reproduced → "retain original advantage as seed-7 old-configuration observation; list old vs new config differences; don't cherry-pick"

## What This Does NOT Claim

- No measurement of membrane potentials, ion channels, or bioelectric mechanisms
- No claim of general memory capacity (task-specific, stimulus-specific)
- 20 surrogates × 10 seeds is a finite budget; no power guarantee
- Arrow segments overlap; not independent
- Single dataset; no cross-device generalization
