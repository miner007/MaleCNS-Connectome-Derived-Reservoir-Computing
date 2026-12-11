# Exp03m — MaleCNS2048 在多感測器輸入量化下的預測效益與工程代價

固定範圍實驗：唯一操控因素 = 輸入資料量化位元數 (unquantized / 12 / 8 / 4 bit)。
模型權重、reservoir 狀態、readout 運算精度保持 FP64 不變。

任務：Silverbox SNLS 80mV 非线性系統標定 — 預測輸出電壓 y(t) (V) 於
H1=1, H5=5, H10=10 個取樣步（610.35 Hz，即 1.64 / 8.19 / 16.38 ms 提前）。
輸入 = 同一台 Silverbox 裝置的兩個物理通道：激勵電壓 u(t) 與輸出電壓 y(t) 的
過去觀測（u 通道 + y 通道，p=q=16 步）。

## 結構
- LOCKED_PROTOCOL.json — 執行前鎖定協議（hash 於評估前固定）
- src/quant.py — 量化器（train-only 校準、飽和統計、bit-packing）
- src/prepare.py — 資料準備（hash 驗證、切分、特徵、矩陣、surrogate、calib）
- src/verify.py — 必要驗證（小案例、洩漏、樣本一致性、暖機、CSV 重算、矩陣對應）
- src/train.py — 訓練 + 全條件評估 → results/formal_predictions.npz
- src/analyze.py — 指標、block bootstrap、對比、payload/latency、曲線 → CSV/JSON
- results/ — 所有輸出
- manifest.json
