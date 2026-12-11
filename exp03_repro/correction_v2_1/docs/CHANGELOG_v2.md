# CHANGELOG — correction_v2 (output scale fix)

## What changed

**One line in `free_run()`:** removed `scaler_y.inverse_transform()`.

correction_v1:
```python
y_pred_scaled = self.readout.predict(H)
y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1,1)).ravel()
```

correction_v2:
```python
y_pred = self.readout.predict(H)
```

**Why:** The readout is trained on RAW y (mV) — `Ridge.fit(H_post, y_train[warmup:])`.
Its output IS in mV. Applying `scaler_y.inverse_transform` treats the mV output
as if it were in scaled-y space, multiplying by y_std (~54) and adding y_mean (~0).
For Silverbox this inflated predictions by ~50×.

**What did NOT change:**
- Readout weights (coef, intercept) — unchanged
- W, Win, b — unchanged
- scaler_u — unchanged (input scaling is correct)
- No retraining, no hyperparameter changes
- ARX/NARX — unchanged (they never had a scaler_y)

## Retracted claims (from correction_v1)

| Claim | Status |
|-------|--------|
| "2048 節點固有不穩定" | **RETRACTED** — was the inverse_transform bug |
| "free-run 機制抹平拓撲" | **RETRACTED** — ESN now tracks signal (RMSE≈45 mV) |
| "ARX/NARX 已良好追蹤系統" | **RETRACTED** as comparative claim — ESN is comparable or slightly better |

## Results (seed=7, output scale corrected)

| Method | multisine | arrow_full | arrow_noex |
|--------|-----------|------------|------------|
| MaleCNS | 44.7 | 44.4 | 35.4 |
| Random ESN | 45.9 | 45.4 | 36.3 |
| Surrogate (20) | 45.8 | 45.4 | 36.3 |
| ARX | 50.6 | 49.9 | 40.1 |
| NARX | 51.8 | 51.4 | 42.2 |

All methods now in the same range (35-52 mV). MaleCNS slightly better than
random/surrogate (Δ≈-1 mV) and better than ARX/NARX (Δ≈-5 to -7 mV).

## Caveats

1. **seed=7 only.** Full 5-seed × 20-surrogate set requires re-inferring
   all 110 saved models (only seed=7 models are in correction_v1/models/).
2. **Loader uses full-data mean** for detrend, not segment-specific.
   Official split + init rules pending verification against
   `sb_load_splits.m` source.
3. **NOT a final official assessment.** This is "output scale corrected,
   existing configuration results."

## Test: scale regression

`tests/test_scale_regression.py` — 6/6 PASS:
- Target: y[t] = 5 + 0.5(y[t-1]-5) + 0.3u[t] (mean≈5, std≈0.2, learnable)
- v2 (fixed): RMSE=0.002, pred mean≈5.0, pred std≈0.2 ✓
- v1 (old): RMSE=1.019, pred mean≈6.0 (wrong by ~1σ) ✗
- Save/load: identical ✓
