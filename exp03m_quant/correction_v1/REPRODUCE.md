# Reproduce (correction_v1)

```bash
cd /home/user/exp03m_quant/correction_v1
python3 src/analyze_corrected.py
```

Reads (read-only, trusted in-experiment artifacts):
- `../results/formal_predictions.npz`
- `../results/prepared.npz`

Writes:
- `results/metrics_by_horizon_bits.csv`
- `results/corrected_persistence.csv` (+ `persistence_matched_*.npy`)
- `results/corrected_payload.csv`
- `results/corrected_contrasts.csv`
- `results/corrected_latency.csv`
- `results/not_measured.json`
- `results/corrected_summary.json`  (single source for all reports)
- `results/corrected_error_vs_bits.png`
- `results/acceptance.json`

No model predictions are regenerated; no retraining; no new datasets/seeds/surrogates/bit-conditions.
Original `LOCKED_PROTOCOL.json`, `results/`, and original reports are left untouched.
