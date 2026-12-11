#!/usr/bin/env python3
"""Build the full code walkthrough DOCX: v8 manuscript pipeline + Config D bridge, all in Cantonese."""
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
import os

doc = Document()
style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(11)

# ===== Title =====
doc.add_heading('Exp03d MaleCNS 主稿 v8 + Silverbox Config D 配對修正 — 完整編碼路徑及廣東話說明', level=0).alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph('')
p = doc.add_paragraph()
p.add_run('份文件涵蓋兩部分: ').bold = True
p.add_run('(A) Exp03d MaleCNS MDPI AI 主稿 v8 嘅完整編碼路徑（由頭到尾），(B) Silverbox Config D 配對修正嘅編碼路徑，以及兩者點樣接埋。每個function都有廣東話說明。')
doc.add_paragraph('')

# ======================================================================
# PART A: v8 Manuscript Coding Path
# ======================================================================
doc.add_heading('A. Exp03d MaleCNS 主稿 v8 — 編碼路徑（由頭到尾）', level=1)

doc.add_heading('A.1 完整執行路徑總覽', level=2)

table = doc.add_table(rows=13, cols=4)
table.style = 'Light Grid Accent 1'
for j, h in enumerate(['步驟', '功能 / 模組', '做咩事', '對應主稿章節']):
    table.rows[0].cells[j].text = h

rows = [
    ('1', 'MaleCNS圖建構\n(§2.1)', '由FlyEM MaleCNS v1.0 connectome撳出top 2048 neurons，203,285條有向邊。Hash-lock (SHA256 d1feaeb8...)。', '§2.1'),
    ('2', 'Reservoir normalization\n(§2.2)', 'Edge weights做log compression，normalize到target spectral radius 0.9。tanh activation, leak 0.5。', '§2.2'),
    ('3', 'Input encoding (Win/b)\n(§2.2)', '每seed生成Gaussian Win (2048×1)同bias b (2048,)。所有graph conditions共用同一Win/b。', '§2.2'),
    ('4', 'Reservoir dynamics\n(§2.2)', 'h(t) = (1-α)·h(t-1) + α·tanh(W·h(t-1) + Win·u(t) + b)。Washout 200 samples。', '§2.2'),
    ('5', 'Readout fitting\n(§2.2)', 'Ridge regression fit W_out on H_train → y_train。α喺{1e-8..1} grid度，用validation NRMSE揀。', '§2.2-2.3'),
    ('6', 'Evaluation metrics\n(§2.3)', 'NRMSE = RMSE/std(y)。Benefit Δ = control - native (positive = native better)。', '§2.3'),
    ('7', 'Benchmark panel N001-N012\n(§2.4)', 'NARMA-10/20, Mackey-Glass, Lorenz-63, channel eq, temporal XOR, looming, low-data, noise stress。30 seeds (1000-1029)。', '§2.4, §3.1'),
    ('8', 'Null-model ladder N013-N020\n(§2.5)', '7級null：edge-count random → degree → degree+strength → degree+community → degree+strength+community (IPF) → weight shuffle → within-source shuffle。', '§2.5, §3.2-3.3'),
    ('9', 'Dynamics/rewiring/lesion N021-N038\n(§2.6)', 'Spectral radius × leak mapping, 10-75% rewiring, targeted vs random lesions, 512/1024 subgraphs。', '§2.6, §3.4-3.8'),
    ('10', 'Structural audit\n(§2.7)', '50 degree-preserving nulls。Reciprocity, transitivity, assortativity, spectral radius。', '§2.7, §3.8'),
    ('11', 'Statistics\n(§2.8)', 'Paired seed bootstrap CI, d_z effect size, Holm + BH multiple comparison correction。TOST for equivalence。', '§2.8'),
    ('12', 'Hash-locked confirmation N039-N040\n(§2.9, §3.9)', 'SHA256-locked protocol freeze。50 fresh seeds (50000-50049)。N039: NARMA-20, N040: Mackey-Glass h=10。', '§2.9, §3.9, §4.1'),
]
for i, row in enumerate(rows):
    for j, val in enumerate(row):
        table.rows[i+1].cells[j].text = val

doc.add_paragraph('')

# --- Function descriptions for v8 ---
doc.add_heading('A.2 各編碼功能嘅廣東話說明', level=2)

def add_func(title, sections):
    doc.add_heading(title, level=3)
    for label, text in sections:
        p = doc.add_paragraph()
        p.add_run(label + ' ').bold = True
        p.add_run(text)

add_func('A.2.1 MaleCNS圖建構 (malecns_top2048.npz)', [
    ('做咩事:', '由FlyEM MaleCNS v1.0 connectome（~166,700 neurons）撳出total synaptic strength最高嘅2048個neurons。保留有向加權邊（203,285條，density 0.0485）。Edge weights係unsigned synaptic strengths。'),
    ('點解要呢個:', '呢個2048-node subgraph係成個實驗嘅「computational substrate」。用top-strength選擇係為咗確保reservoir有足夠嘅connectivity（density 0.0485）。唔係try to reproduce成個CNS嘅biophysics，而係extract一個fixed structural prior。'),
    ('Hash-lock:', 'NPZ檔案嘅SHA256 (d1feaeb8b3753623fdba8a42c9a0267fc64dbeaffa6582c1234fb3ecf375f9d9) 被freeze。成個實驗（40個experiments）都用同一份圖。如果hash唔對，就代表圖被swap咗，所有結果都要重跑。'),
])

add_func('A.2.2 Reservoir normalization (normalize_graph)', [
    ('做咩事:', '將圖嘅edge weights做兩步處理：(1) log compression: W → sign(W)·log1p(|W|/median)，壓縮dynamic range；(2) spectral radius normalization：scale到target 0.9。'),
    ('點解要呢個:', 'Raw synaptic strengths嘅dynamic range好大（有些10⁻⁶，有些10³）。唔壓縮嘅話，tanh activation會saturate，reservoir就冇meaningful dynamics。Spectral radius 0.9係reservoir computing嘅standard setting，確保echo state property（state唔會diverge）。'),
    ('技術重點:', 'Spectral radius係largest eigenvalue magnitude（唔係operator 2-norm）。對於directed asymmetric matrix，兩個唔同。呢個normalization確保native同surrogate用同一個dynamical regime。'),
])

add_func('A.2.3 Input encoding (Win/b generation)', [
    ('做咩事:', '每seed用RNG生成Win (2048×1, N(0, input_scale))同bias b (2048, N(0, bias_scale))。Native同surrogate reservoirs共用同一份Win+b。'),
    ('點解要呢個:', 'Win決定咗external input點樣project入reservoir。如果native同surrogate用唔同Win，就無法attribution——performance差係圖嘅功劳定係input mapping嘅功劳？共用Win確保「只有W（recurrent matrix）唔同」。'),
    ('Config D bridge:', '呢個「共用Win/b」嘅原則喺Exp03d係per-seed（30 seeds），每seed所有graphs共用。但喺Silverbox Config C，呢個原則被violate咗——每張圖各自抽Win/b。Config D就係修正呢個violation。'),
])

add_func('A.2.4 Reservoir dynamics (state update)', [
    ('做咩事:', 'h(t) = (1-α)·h(t-1) + α·tanh(W·h(t-1) + Win·u(t) + b)，其中α=0.5 (leak rate)。由h(0)=0開始，連續rollout過成個input stream。'),
    ('點解要呢個:', 'Leak rate α控制reservoir嘅memory timescale。α=0.5係standard setting，俾reservoir有moderate memory（唔太short-sighted，唔太sticky）。Spectral radius ρ=0.9控制dynamical regime。兩者共同決定reservoir point喺stable/edge-of-chaos/chaotic邊度。'),
    ('技術重點:', 'State唔reset at train/val/test boundaries——preserve temporal continuity。Washout 200 samples係為咗attenuate zero-initial-state嘅effect。'),
])

add_func('A.2.5 Readout fitting (Ridge regression)', [
    ('做咩事:', '喺training segment (5000 samples) fit W_out by Ridge regression: min Σ||y - (W_out·h + c)||² + λ·||W_out||²_F。α grid {1e-8, 1e-6, 1e-4, 1e-2, 1}，用validation NRMSE揀best α。'),
    ('點解要呢個:', 'Readout係reservoir computing嘅supervised learning部分。Ridge (L2-regularized linear regression) 係standard readout，因為reservoir states係high-dimensional (2048-d)而samples相對少 (5000)，regularization防止overfitting。'),
    ('技術重點:', 'α selection只用validation set，唔用test set。Test set係held-out，只用一次。呢個係standard ML hygiene。'),
])

add_func('A.2.6 Evaluation metrics (NRMSE + benefit Δ)', [
    ('做咩事:', 'NRMSE = RMSE / max(SD(y), 1e-12)。Benefit Δ = NRMSE_control - NRMSE_native。Positive Δ = native better。'),
    ('點解要呢個:', 'NRMSE將error normalize到target嘅variability，使唔同task可以用同一個scale比較。Benefit Δ統一方向（positive = native better），方便跨task比較。'),
    ('Config D bridge:', 'Config D嘅H3用RMSE (mV) 而唔係NRMSE，因為Silverbox係voltage reconstruction（units matter）。H1用MSE of standardized input（dimensionless）。H2用RMSE of pair differences (mV)。'),
])

add_func('A.2.7 Null-model ladder (N013-N020)', [
    ('做咩事:', '7級progressively stronger nulls：(N013) edge-count random → (N014) degree-preserving 2-edge swaps → (N015) + IPF strength matching → (N016) + community-pair edge counts → (N017) 最強：degree+strength+community all matched → (N018) global weight shuffle → (N019) within-source weight shuffle。'),
    ('點解要呢個:', '核心attribution logic：如果MaleCNS beat一個weak random graph，可能只係因為佢有more connections或者higher degree。逐步match走呢啲properties，如果residual advantage仍然存在，就代表exact wiring有computational value beyond simple graph statistics。N017係strongest null——如果MaleCNS仲beat佢，evidence就最強。'),
    ('技術重點:', 'Degree-preserving rewiring用directed 2-edge swaps: a→b, c→d 換做 a→d, c→b，reject duplicates同self-loops。IPF (iterative proportional fitting) alternating rescale rows/columns to match node strengths。Community labels frozen from native graph（唔係per-surrogate re-detect）。'),
])

add_func('A.2.8 Dynamics/rewiring/lesion (N021-N038)', [
    ('做咩事:', 'N021-N026: spectral radius (0.5-1.3) × leak (0.1-0.9) grid，track topology effect how it changes with dynamical regime。N027-N030: 10/25/50/75% degree-preserving rewiring (dose-response)。N031-N034: targeted (inter-community, strong-edge, weak-edge, reciprocal) vs random equal-count lesions。N035-N038: 512/1024-node subgraphs (top-strength vs random)。'),
    ('點解要呢個:', '呢啲experiments測試topology effect嘅boundary conditions。如果advantage只在特定spectral radius/leak下出現，就代表anatomy唔可以独立於dynamics interpretation。Rewiring dose-response測試exact wiring嘅sensitivity。Lesion experiments test mechanistic specificity（邊類edges最重要）。'),
])

add_func('A.2.9 Structural audit (50 nulls)', [
    ('做咩事:', '生成50個degree-preserving random nulls，compare MaleCNS vs null distribution on: reciprocity (0.449 vs 0.081), transitivity (0.292 vs 0.155), assortativity (0.097 vs -0.045), spectral radius (4841 vs 1895)。'),
    ('點解要呢個:', '证明2048-node subgraph有substantial structure beyond degree sequence。如果所有structural metrics都同degree null一樣，就唔需要进一步attribution——performance差可能完全由degree sequence explain。Audit confirms度呢個唔係case。'),
])

add_func('A.2.10 Statistics (bootstrap, Holm, TOST)', [
    ('做咩事:', 'Paired seed bootstrap (B=2000) for 95% CI。d_z effect size。Holm procedure for familywise correction。Benjamini-Hochberg for FDR。TOST (two one-sided tests) for equivalence to ±0.01 NRMSE margin。'),
    ('點解要呢個:', '40個experiments × multiple endpoints = multiple comparisons problem。Holm控制FWE，BH控制FDR。TOST將「statistically significant」同「practically meaningful」分開——N039嘅effect statistically significant但within ±0.01 margin（practically small）。'),
    ('Config D bridge:', 'Config D用seed-level paired bootstrap (B=2000, rng seed 20261103) + exact two-sided sign test (10/10 → p=0.001953)。唔用Holm/BH因為只有3個endpoints (H1/H2/H3)，唔需要family-wise correction。'),
])

add_func('A.2.11 Hash-locked confirmation (N039/N040)', [
    ('做咩事:', 'Protocol freeze: SHA256 lock file (9dfa6309...) with frozen_utc timestamp。40個experiments嘅code/config/graph全部hash-locked。N039+N040用50 fresh seeds (50000-50049)，same conditions，locked protocol。'),
    ('點解要呢個:', 'Exploratory (N001-N038) 可能overfit to specific seeds。Fresh seeds + locked protocol確保confirmatory results唔受exploratory analysis嘅influence。N039: ΔNRMSE=0.005563 (within ±0.01 margin, practically small)。N040: ΔNRMSE=0.010661 (exceeds margin, 19.4% relative reduction)。'),
    ('Config D bridge:', 'Config D嘅CONFIG_D_LOCK.md用同樣嘅hash-locking principle：喺viewing results之前lock protocol + code + assets嘅SHA256。但Config D唔係preregistration——佢係「pre-locked subsequent analysis on existing data」（researcher已經睇過舊results）。'),
])

# ======================================================================
# PART B: Config D
# ======================================================================
doc.add_heading('B. Silverbox Config D 配對修正 — 編碼路徑', level=1)

doc.add_heading('B.1 執行路徑', level=2)
table_b = doc.add_table(rows=8, cols=4)
table_b.style = 'Light Grid Accent 1'
for j, h in enumerate(['步驟', '功能', '做咩事', '輸出']):
    table_b.rows[0].cells[j].text = h
rows_b = [
    ('1', 'CONFIG_D_LOCK', '核對Config C資產hash，鎖定修正規則（喺睇結果之前）', 'CONFIG_D_LOCK.md'),
    ('2', 'load_shared_assets()', '載入數據、scaler、21張圖、29延遲、500對', 'u_tr_s, u_te_s, graphs, K, pairs'),
    ('3', 'generate_win_b(seed)', '核心修正：每seed一份Win+b，21圖共用', 'Win+b + SHA256'),
    ('4', 'compute_combo()', '每圖推進reservoir一次，計H1/H2/H3', 'rmse_h3, rmse_h2, h1_gains'),
    ('5', 'atomic_write_json()', '原子寫入checkpoint，斷點續跑', 'config_d_checkpoint.json'),
    ('6', '驗證（3路徑）', 'Win-b hash一致 + metrics≤1e-6', 'VERIFICATION.json'),
    ('7', '正式批次+分析+論文', '210組合→統計→C/D表→v5→ZIP', 'MANUSCRIPT_v5, ZIP'),
]
for i, row in enumerate(rows_b):
    for j, val in enumerate(row):
        table_b.rows[i+1].cells[j].text = val

doc.add_paragraph('')
doc.add_heading('B.2 各function廣東話說明', level=2)

add_func('B.2.1 generate_win_b(seed) — 核心修正', [
    ('做咩事:', 'default_rng(seed) → Win = rng.normal(0, 0.5, (2048,1)) → b = rng.normal(0, 0.01, 2048)。只抽一次，21張圖共用。'),
    ('Config C嘅bug:', 'run_followup.py喺graph loop入面抽Win/b，即係每張圖都抽新嘅。21張圖有21份唔同Win/b，violate咗「shared input mapping」原則。'),
    ('Config D修正:', '將Win/b generation移到graph loop外面。RNG call顺序固定，所以同seed一定生成同Win/b，獨立於圖順序同checkpoint狀態。'),
    ('同Exp03d嘅關係:', 'Exp03d嘅Win/b generation原理完全一樣——per-seed, shared across all graph conditions。Config D就係將呢個原則正確apply到Silverbox。'),
])

add_func('B.2.2 compute_combo() — H1/H2/H3計算', [
    ('做咩事:', '推進reservoir（train + test），fit Ridge readout，計三個指標。29個延遲共用同一份state。'),
    ('H1 (同Exp03d嘅memory task類似):', 'Probe: u_t → u_(t-k) (baseline) vs [u_t, h_t] → u_(t-k) (state)。G(k) = MSE_base - MSE_state。Exp03d嘅N003 (delayed memory) 用squared correlation；Config D用MSE difference。兩者都係test「state入面有冇input冇嘅past information」。'),
    ('H2 (Silverbox-specific):', '500對「當下u相近但history唔同」嘅time points。計pair-error RMSE。Exp03d冇直接對應——呢個係Silverbox task-specific嘅measurement。'),
    ('H3 (對應Exp03d嘅NRMSE):', 'Full-segment RMSE (mV)。Exp03d用NRMSE（dimensionless）；Config D用absolute RMSE（mV），因為voltage units matter for Silverbox。'),
])

add_func('B.2.3 atomic_write_json() + checkpoint', [
    ('做咩事:', 'temp file + os.replace()（atomic rename）。每個combo完成先write。'),
    ('同Exp03d嘅關係:', 'Exp03d用execution ledger（JSONL append）做checkpoint。Config D用single JSON checkpoint（atomic overwrite）。兩者目的一樣：crash-safe resume。Exp03d跑40 experiments × 30 seeds = 1200 runs，用append-style ledger更scalable。Config D只有210 combos，single JSON夠用。'),
])

add_func('B.2.4 驗證（3條路徑）', [
    ('做咩事:', 'Path A: 空目錄，正常圖順序。Path B: 空目錄，反轉圖順序。Path C: 中斷1組合後續跑。三條路徑嘅Win/b SHA256 + per-combo metrics要完全一致。'),
    ('點解要呢個:', 'Config D嘅核心claim係「Win/b generation獨立於圖順序」。如果反轉圖順序會產生唔同Win/b，就代表RNG state被graph loop pollute咗。三條路徑全部PASS先可以跑正式批次。'),
    ('同Exp03d嘅關係:', 'Exp03d用acceptance tests + QA gates做verification。Config D用更focused嘅3-path check，因為佢只修正一個specific bug（Win/b pairing）。'),
])

# ======================================================================
# PART C: Bridge
# ======================================================================
doc.add_heading('C. 兩者點樣接埋（Bridge）', level=1)

table_c = doc.add_table(rows=9, cols=3)
table_c.style = 'Light Grid Accent 1'
for j, h in enumerate(['維度', 'Exp03d (v8 主稿)', 'Silverbox Config D']):
    table_c.rows[0].cells[j].text = h

bridge_rows = [
    ('Reservoir', 'MaleCNS 2048, 203,285 edges, log compress, sr=0.9, tanh, leak=0.5', '完全相同（同一份malecns_top2048.npz, 同一normalize）'),
    ('Input mapping', 'Per-seed Win+b, shared across all graph conditions', 'Config C violate咗（per-graph Win/b）→ Config D修正為per-seed shared'),
    ('Surrogates', 'Per-experiment: 1-3 fixed nulls (degree, strength, community, IPF)', '20 fixed community-degree-swap surrogates (seeds 7000-7019) + IPF'),
    ('Seeds', '30 exploratory (1000-1029) + 50 confirmatory (50000-50049)', '10 paired (0-9)'),
    ('Task', 'NARMA-20, Mackey-Glass, N benchmarks (synthetic)', 'Silverbox SNLS 80mV free-run (real circuit, multisine)'),
    ('Metric', 'NRMSE (dimensionless)', 'H3: RMSE (mV); H1: MSE of standardized input; H2: pair-error RMSE (mV)'),
    ('Statistics', 'Paired seed bootstrap + Holm + TOST', 'Seed-level bootstrap (B=2000) + exact sign test'),
    ('Protocol lock', 'SHA256 preregistration freeze (N039/N040)', 'CONFIG_D_LOCK.md (pre-locked subsequent analysis, not preregistration)'),
]
for i, row in enumerate(bridge_rows):
    for j, val in enumerate(row):
        table_c.rows[i+1].cells[j].text = val

doc.add_paragraph('')
p = doc.add_paragraph()
p.add_run('核心bridge: ').bold = True
p.add_run('Config D嘅Win/b修正就係將Exp03d嘅「per-seed shared input mapping」原則正確apply到Silverbox。Exp03d由頭到尾都遵守呢個原則（native同surrogate共用Win/b），所以佢嘅attribution ladder（N013-N020）係valid嘅。Silverbox Config C violate咗呢個原則，所以Config D需要修正。修正後，Silverbox嘅MaleCNS vs surrogate comparison先至同Exp03d有相同嘅attribution validity。')

p = doc.add_paragraph()
p.add_run('邏輯鏈: ').bold = True
p.add_run('Exp03d证明「exact wiring > matched graph statistics」喺synthetic tasks（N039/N040）。Silverbox Config D測試呢個effect有冇transfer到real circuit嘅voltage reconstruction。Config D嘅H1（history decoding）提供mechanistic bridge：如果MaleCNS state解碼更多input history，就解釋點解佢reconstruct voltage更好（H3）。H2（matched pairs）測試呢個history advantage有冇specifically help reconstruct「similar current, different history」嘅output differences。')

# ===== Reproduce =====
doc.add_heading('D. 重跑命令', level=1)
for line in [
    '# Exp03d (v8 主稿):',
    '#   由 execution package 跑 (見 v8 manuscript §2.9, Supplementary)',
    '#   40 experiments, 30+50 seeds, SHA256-locked protocol',
    '',
    '# Silverbox Config D:',
    'cd /home/user/silverbox_memory_paired_d',
    'OMP_NUM_THREADS=8 python3 src/run_config_d.py --verify   # 技術檢查',
    'OMP_NUM_THREADS=8 python3 src/run_config_d.py            # 正式批次 (210 combos)',
    '# 斷點續跑：再跑同一條命令，已完成combo自動skip',
]:
    p = doc.add_paragraph()
    run = p.add_run(line)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)

# Save
out_path = "/home/user/silverbox_memory_paired_d/FULL_CODE_WALKTHROUGH.docx"
doc.save(out_path)
print(f"Saved: {out_path} ({os.path.getsize(out_path)} bytes)")
