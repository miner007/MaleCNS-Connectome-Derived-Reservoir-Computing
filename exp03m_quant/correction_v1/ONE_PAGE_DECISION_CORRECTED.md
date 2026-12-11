# ONE PAGE DECISION (CORRECTED v1) — Exp03m: MaleCNS2048 在多感測器輸入量化下的預測效益與工程代價

**任務**：Silverbox SNLS 80 mV（610.35 Hz，131072 取樣，214.7 s；同一裝置 U 激勵探頭 + Y 輸出探頭），
預測輸出電壓 y(t+h)。主要 horizon **H1**（1.64 ms）。
**設計**：模型在未量化 train 訓練、設定固定；只改 evaluation 輸入位元（float64 / 12 / **8（主要）** / 4）。
**性質**：事後探索性延伸（Silverbox 已用於 Exp03k）；非預註冊、非獨立外部確認。
**誤差要求**：APPLICATION_REQUIREMENT_UNSPECIFIED → 最終採用判定 **UNDETERMINED**。
（本頁所有數字由 `correction_v1/src/analyze_corrected.py` 從保存的逐筆預測產生，非手抄。）

## 修正後主要表（8-bit，H1，MAE/V；ESN = 各 seed MAE 再平均）

| 方法 | 8-bit MAE | 未量化 MAE | 絕對退化 | 相對退化 |
|---|---|---|---|---|
| ridge_arx（實用基線） | 0.001285 | 0.000286 | +0.000999 | +349.0% |
| random ESN | 0.002086 | 0.000205 | +0.001881 | +916.1% |
| **MaleCNS2048** | 0.002819 | 0.000204 | +0.002615 | +1280.6% |
| surrogate_3001 | 0.002823 | 0.000204 | +0.002619 | +1283.6% |
| surrogate_3002 | 0.002821 | 0.000204 | +0.002617 | +1282.1% |
| surrogate_3003 | 0.002819 | 0.000204 | +0.002615 | +1280.8% |
| surrogate pooled（標記） | 0.002821 | — | — | — |

- H5、H10 分開報告（`metrics_by_horizon_bits.csv`）：8-bit 下排序一致（ridge < random ESN < MaleCNS ≈ surrogate），
  相對退化隨 horizon 增大而下降（H1 最大，H10 最小：MaleCNS +12.0%、ridge +2.6%）。
- 未量化誤差很小（~2e-4 V），故**相對百分比很大**（H1 達 +1000% 級）；絕對退化（V）才是可比較量，兩者並列。

## 修正後主要對比（8-bit，H1；paired block bootstrap L=11, B=2000, seed 20261015）

| 對比 | 點估計 (V) | 一般 95% CI | Bonferroni 調整 CI (1−0.05/3) | 判定 |
|---|---|---|---|---|
| **M2** MaleCNS − pooled surrogate | −0.00000201 | [−2.33e-6, −1.78e-6] | [−2.35e-6, −1.77e-6] | 普通與調整皆排除 0 |
| **M3** MaleCNS − ridge_arx | +0.00153412 | [+0.001486, +0.001583] | [+0.001483, +0.001585] | 普通與調整皆排除 0 |
| MaleCNS − random ESN | +0.000733 | [+0.000711, +0.000764] | [+0.000710, +0.000766] | 排除 0 |
| MaleCNS − persistence_matched | −0.02079 | [−0.02165, −0.01995] | [−0.02173, −0.01987] | 排除 0 |
| ridge_arx − persistence_matched | −0.02233 | [−0.02317, −0.02148] | [−0.02327, −0.02140] | 排除 0 |

- **M2 原始 95% CI 排除 0**（不再寫「包含 0」）。但 ~2 µV 的差異**是否具有工程價值，不能由統計顯著性決定**
  （未量化誤差 ~200 µV，2 µV 是其中 ~1%）。
- **CI 範圍限定**：「對保存的指定種子與指定 surrogate 模型取平均後，進行配對時間區塊重抽樣」；
  **不涵蓋**重新生成 seed/surrogate 的全部變異。
- **多重比較**：協議明定 family=3，但 M1 為描述性表（非比較），實際主要比較為 2（M2、M3）。
  **保守保留較嚴的 /3 門檻**（不用較寬門檻換顯著性）；差異已如實記錄於 CORRECTION_RECORD.md。

## 公平 persistence（修正）
- 原 `persistence` = y(t)（與特徵同時刻、未量化）→ **資訊不公平**的近完美參照，重命名
  `persistence_unquantized_reference`（保留，標記非匹配資訊）。不再稱「理論下界／最愚蠢基線」。
- 新增 `persistence_matched_input` = 用**相同 train-only 量化器**重建的 y_hat(t) 預測 y(t+h)，
  以未量化 y(t+h) 評分、相同 sample id。H1 MAE：uq 0.02359249 / 12-bit 0.02359316 / **8-bit 0.02361207** / 4-bit 0.02571186 V。
- 公平對比（本輪更正分析）：ridge_arx 與 MaleCNS 都遠優於 matched persistence（−0.0223 V / −0.0208 V，皆顯著）。

## 修正後 payload（理論緊密打包，非 true bit packing；無實體 packed stream）
2 通道 × 16,372 更新：

| 條件 | bits/值 | 總 bytes | B/update | 相對 float64 |
|---|---|---|---|---|
| float64 | 64 | 261,952 | 16 | 100% |
| 12-bit | 12 | 49,116 | 3 | 18.75% |
| 8-bit | 8 | 32,744 | 2 | **12.5%** |
| 4-bit | 4 | 16,372 | 1 | 6.25% |

**8-bit 相對於 float64 是 8 倍縮減（−87.5%），不是 64 倍。** 排除 metadata（時間戳/mask/封包 header）。
原始浮點檔案的存儲格式 ≠ 感測器原生 ADC 精度 ≠ 真實鏈路格式。**不由 payload 推算節能。**

## 延遲（收窄）
既有數字重標記為「**預先建好特徵下的局部更新＋readout 微基準**」；每臂同名欄位**只保留最後一個 seed**
（非五種子平均）；**未含**量化與歷史特徵建立。端到端串流延遲、部署實時餘裕、persistence 零延遲實測 → **NOT_MEASURED**。
（ridge 0.050 ms/步；ESN 族 0.127–0.134 ms/步；MaleCNS 全 5000 步窗口 361.7 ms — 皆微基準/確定性運算，非部署實測。）

## 融合結論（收窄）
本輪**沒有** Y-only 對 U+Y 的控制比較，也**沒有**隔離 reservoir 的因果貢獻。
可寫：「使用 U/Y 歷史的模型在本設定下取得相應預測結果；**融合本身的增益未被單獨測試**。」
（撤回「融合＋reservoir 證實帶來效益」。）

## 工程判定（分開陳述，不混用）
1. **未量化排序**：MaleCNS ≈ random ESN ≈ surrogate（~0.000204 V）略優於 ridge（0.000286 V）— 差距 <10%。
2. **8-bit 排序**：ridge (0.001285) < random ESN (0.002086) < MaleCNS (0.002819) ≈ surrogate — **ridge 最耐量化**。
3. **量化退化**：H1 絕對退化 ridge +0.0010 V < random +0.0019 V < MaleCNS +0.0026 V ≈ surrogate；
   相對退化 MaleCNS 最大（H1 +1281%），ridge 最小（+349%）。
4. **MaleCNS 對指定 surrogate**：−0.000002 V（CI 排除 0，但 ~2 µV，工程價值未建立）。
5. **理論 payload**：8-bit = float64 的 12.5%（8× 縮減）。
6. **應用誤差門檻**：未指定（UNSPECIFIED）。
7. **實際通訊/能源/端到端部署收益**：未量測（NOT_MEASURED）。

**不寫**：MaleCNS 在所有條件最差；MaleCNS = surrogate；統計顯著=值得採用；8-bit 精度可接受；
4-bit 工程上不可用；已證明應採用 ridge+8-bit。

## 可支持的研究結論
**輸入精度降低改變了模型的相對性能；本設定下 MaleCNS 的 H1 量化退化大於 ridge，尚未建立額外工程收益。**
MaleCNS 對 matched surrogate 的差異在統計上可分辨（~2 µV）但遠小於未量化誤差量級，不構成工程採用依據。
最終採用判定：**UNDETERMINED**（APPLICATION_REQUIREMENT_UNSPECIFIED）。結案，不擴展研究。
