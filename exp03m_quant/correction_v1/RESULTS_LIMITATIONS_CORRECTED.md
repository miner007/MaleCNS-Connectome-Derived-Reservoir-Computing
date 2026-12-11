# Results (CORRECTED v1, English)

**Task.** Input-quantization tolerance of a 2048-node MaleCNS connectome reservoir
(MaleCNS2048) on a real two-sensor prediction task: the Silverbox SNLS 80 mV nonlinear
circuit (Gustafsson et al. 2013; 610.35 Hz, 131,072 samples, 214.7 s). Two physically
related channels of the same device — input probe u(t) and output probe y(t) — are fused
into 32 past-observation features predicting the output voltage y(t+h) (h ∈ {1,5,10};
primary h=1, 1.64 ms).

**Design (unchanged).** Models trained on unquantized train data with fixed settings; only
the *evaluation* input precision varied (float64 reference, 12-bit, **8-bit (primary)**,
4-bit) via train-calibrated fixed-range per-channel quantizers applied at the raw channel
level before history-feature construction. Targets were never quantized. Arms: persistence
(see correction C4), ridge ARX (practical baseline), random ESN (5 shared init seeds),
MaleCNS2048 (5 seeds, shared non-topology factors), and 3 independent community-degree-swap
surrogates (exact node degree + exact community-block edge counts, IPF strength; 5 Win/bias
seeds each). All arms shared identical features, splits, scorable samples, and warmup/reset
rules. **This correction re-derives all reported tables from the saved per-prediction
arrays; no model was retrained or regenerated.**

## Corrected results (primary: 8-bit, H1, MAE in volts; ESN = mean of per-seed MAE)

| method | 8-bit MAE | unquantized MAE | abs degradation | rel degradation |
|---|---|---|---|---|
| ridge ARX | 0.001285 | 0.000286 | +0.000999 | +349.0% |
| random ESN | 0.002086 | 0.000205 | +0.001881 | +916.1% |
| MaleCNS | 0.002819 | 0.000204 | +0.002615 | +1280.6% |
| surrogate_3001 / 3002 / 3003 | 0.002819–0.002823 | 0.000204 | +0.002615–0.002619 | +1281–1284% |
| surrogate (pooled, marked) | 0.002821 | — | — | — |

H5 and H10 are reported **separately** (`metrics_by_horizon_bits.csv`); the 8-bit ranking is
consistent across horizons (ridge < random ESN < MaleCNS ≈ surrogate) and relative
degradation shrinks with horizon (H1 largest, H10 smallest: MaleCNS +12.0%, ridge +2.6%).
Because the unquantized error is very small (~2×10⁻⁴ V), **relative percentages are large
(H1 ~+1000%) and must be read alongside the absolute degradation in volts.**

**Primary contrasts (8-bit, H1; paired time-block bootstrap L=11, B=2000, seed 20261015).**
- **M2 MaleCNS − pooled matched-surrogate = −0.00000201 V.** Ordinary 95% CI
  [−2.33×10⁻⁶, −1.78×10⁻⁶]; Bonferroni-adjusted CI (1−0.05/3) [−2.35×10⁻⁶, −1.77×10⁻⁶].
  **Both exclude zero.** The difference is ~2 µV — resolvable statistically but ~1% of the
  unquantized error; **engineering value is not established by significance.**
- **M3 MaleCNS − ridge ARX = +0.00153412 V.** Ordinary 95% CI [+0.001486, +0.001583];
  adjusted [+0.001483, +0.001585]. Both exclude zero — MaleCNS is worse than the linear
  baseline at 8-bit.
- MaleCNS − random ESN = +0.000733 V (CI excludes 0). MaleCNS and ridge both beat the
  **matched-input** persistence (−0.0208 V, −0.0223 V; CIs exclude 0).

**Fair persistence (correction C4).** The original "persistence" used y(t) at the same instant
as the feature (an unfair, near-perfect reference); it is now labeled
`persistence_unquantized_reference`. The new `persistence_matched_input` predicts y(t+h) from
the quantized y_hat(t) (same train-only quantizer), scored against unquantized y(t+h) on the
same sample ids: H1 MAE uq 0.02359249 / 12-bit 0.02359316 / 8-bit 0.02361207 / 4-bit
0.02571186 V.

**Payload (correction C2; theoretical tight-packed, NOT true bit packing, no physical stream
emitted).** 2 channels × 16,372 updates: float64 261,952 B (16 B/update, 100%); 12-bit
49,116 B (18.75%); **8-bit 32,744 B (12.5%)**; 4-bit 16,372 B (6.25%). **8-bit is an 8×
reduction (−87.5%) vs float64, not 64×.** Excludes timestamps/mask/headers. The source
float file's storage format is neither the sensor's native ADC precision nor a real link
format; **no energy is inferred from payload.**

## Interpretation
Reducing input precision changes the **relative ranking** of the models: at 8-bit the linear
baseline is the most robust arm (smallest absolute and relative degradation), MaleCNS
degrades most, and MaleCNS is statistically indistinguishable in *magnitude* from its
matched surrogates (a ~2 µV difference that does not carry established engineering value).
No Y-only vs U+Y control and no isolated-reservoir causal test were run, so the *fusion*
contribution is not isolated; models using U/Y history achieve the corresponding prediction
results in this configuration.

# Limitations (corrected)
1. **Ex post facto exploratory extension** (Silverbox used in Exp03k where MaleCNS outcomes
   were viewed); execution-time lock only, not a preregistration or independent confirmation.
2. **Application requirement unspecified** → the deployment question ("same acceptable error,
   fewer bits?") is **UNDETERMINED**; error–bit curves reported only.
3. **Deployed-model tolerance, not retraining optimum** (per-bit retrained optima not measured).
4. **Single device / single dataset**; no cross-device or cross-dataset generalization claim.
5. **Theoretical payload, not measured communication**; not an INT8/int4 deployment (all model
   math FP64); **no energy measured** — no energy-savings claim.
6. **Latency** = pre-built-feature local update+readout micro-benchmark; per-arm name retains
   the **last seed only** (not a 5-seed mean); excludes quantize + feature-assembly.
   End-to-end streaming / deployment margin / persistence latency = **NOT_MEASURED**.
7. **Statistical scope.** Block-bootstrap CIs reflect within-test-segment time variability of
   the saved specified seeds/surrogates; they do **not** cover seed or surrogate regeneration
   variability. Surrogate conclusions bounded by 3 instances. The protocol's stated family
   (3) vs actual primary comparisons (2) is documented; the stricter /3 threshold retained.
   The block-length provenance wording ("test-segment ACF" vs "train/val dependency") is not
   fully reconcilable from the record and is flagged, not back-dated.
8. **Out of scope (future work):** async updates, packet loss, synchronization, FOA/LSM/
   pruning, new hardware, energy measurement, per-bit retraining, fusion isolation control.

**What this does NOT claim:** MaleCNS is worst in all conditions; MaleCNS = surrogate
(a ~2 µV CI that excludes 0 is a tiny resolvable difference, not equivalence, not value);
statistical significance ⇒ worth adopting; 8-bit accuracy is acceptable; 4-bit is
engineeringly unusable; ridge+8-bit should be adopted.
