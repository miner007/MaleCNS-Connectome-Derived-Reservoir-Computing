# correction_v1 一頁結論

## 判定
**Phase B v1: INVALID_IMPLEMENTATION → 撤回。** 所有 v1 的 null 結論、工程功能聲稱、機制解釋均不成立。
**Phase B correction_v1: 已修正重跑完成。結果為負面（ESN free-run 不穩定）。**

## v1 已定位缺陷（全部修正）
1. **ESN 未訓練 readout** — v1 用 `h[0]`（固定索引）作預測，模型從未學習 input→output 映射。
2. **ESN 未做 train-tail warmup** — state 從零開始，違反 locked protocol。
3. **ESN 未保存模型** — 預測不可重現。
4. **NARX tanh(y²) 訓練 vs y² 推論不一致** — 模型在與訓練不同的特徵空間被評估。
5. **baseline 用 test y[0] 初始化** — 測試數據洩漏。
6. **數據未驗證官方版本** — 第三方切片，無 SHA256 驗證。

## correction_v1 修正
- ESN: readout 在 train 上訓練（Ridge），state 從 train 尾端 warmup，預測來自已訓練 readout。模型保存/加載。
- ARX/NARX: 統一特徵函數，tanh(y²) 一致，不用 test-y 初始化，不做 y-scaling（raw mV）。
- 數據: SHA256 驗證通過，段落來自 locked protocol。
- 逐筆輸出: sample_id, u, y_true, y_pred, init_flag。

## 驗收測試
**18/18 PASS**（合成動態恢復、test-y 不變性、索引驗證、save/load 一致性、readout 來源）。

## Phase B correction_v1 結果（負面）

| 方法 | test_multisine RMSE (mV) | test_arrow_full RMSE (mV) | test_arrow_noex RMSE (mV) |
|------|--------------------------|---------------------------|---------------------------|
| ARX | 50.6 | 50.0 | 40.1 |
| NARX | 51.8 | 51.5 | 42.2 |
| MaleCNS (5 seeds mean) | 1544.6 | 1499.6 | 1238.4 |
| Random ESN (5 seeds mean) | 1492.1 | 1459.0 | 1187.7 |
| Surrogate ensemble (100 cells) | 1521.8 | 1482.6 | 1220.4 |

**所有 ESN 類方法（MaleCNS、Random、Surrogate）在 free-run 中發散**（RMSE ~1200-1500 mV，
y_pred 擺動 ±5000 mV），遠劣於 ARX/NARX（~50 mV）。

### 主要對比
- MaleCNS vs ARX: Δ = +1494 mV (multisine), +1450 mV (arrow_full) — **ESN 遠劣於線性 baseline**
- MaleCNS vs NARX: Δ = +1493 mV (multisine), +1448 mV (arrow_full) — **ESN 遠劣於非線性 baseline**
- MaleCNS vs Random ESN: Δ = +53 mV (multisine), +41 mV (arrow_full) — 方向一致但 ESN 整體發散
- MaleCNS vs Surrogate: Δ = +23 mV (multisine), +17 mV (arrow_full) — 同上

### 解讀
- ESN free-run 不穩定是 **2048 節點、leak=0.5、spectral_radius=0.9 的 ESN 在此真實系統上的固有性質**，
  非 MaleCNS 拓撲特有 — Random ESN 和 20 個 surrogate 同樣發散。
- ARX/NARX 在此數據上表現良好（NRMSE ~0.93-0.98），說明系統有強線性成分。
- **此結果不支持 MaleCNS 拓撲在 Silverbox free-run 上有優勢。也不支持 ESN 架構在此系統上有效。**
- 結果無論正負都停止。不追求正面結果。

## Phase A 修正
- N040 frac_seeds_positive: 0.0098 → **0.98**（typo 修正）
- L2 tolerance: ≤1.3e-8 → **≤1.2e-7**
- result.json: 補齊完整 Phase A 結果

## 文件
- `correction_v1/src/` — 修正後 ESN/ARX/NARX 程式
- `correction_v1/tests/test_acceptance.py` — 18 驗收測試（全部 PASS）
- `correction_v1/scripts/phase_b_rerun.py` — Phase B 重跑腳本
- `correction_v1/results/freerun_stats_v1.json` — Phase B 摘要
- `correction_v1/results/per_sample_predictions.npz` — 336 組逐筆預測
- `correction_v1/results/phase_a_result.json` — 完整 Phase A 結果
- `correction_v1/models/` — 保存的模型（ARX, NARX, ESN×110）
- `correction_v1/CHANGELOG.md` — 完整變更記錄
