#!/usr/bin/env python3
"""Generate Cantonese code walkthrough DOCX for Config D."""
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
import os

doc = Document()
style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(11)

doc.add_heading('Silverbox Config D 配對修正 — 程式碼路徑及廣東話說明', level=0).alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph('')

p = doc.add_paragraph()
p.add_run('實驗目的: ').bold = True
p.add_run('修正 Config C 入面每個 seed 嘅 21 張圖各自生成唔同 Win/b 嘅問題。Config D 確保同一個 seed 入面所有圖共用同一份輸入映射，符合原協議嘅「配對初始化」要求。')

p = doc.add_paragraph()
p.add_run('執行路徑: ').bold = True
p.add_run('資產核對 → 小型驗證（3條路徑）→ 正式批次（210組合）→ 統計分析 → 論文整合 → 交付')
doc.add_paragraph('')

# Pipeline table
doc.add_heading('一、完整執行路徑（由頭到尾）', level=1)
table = doc.add_table(rows=8, cols=4)
table.style = 'Light Grid Accent 1'
for j, h in enumerate(['步驟', '功能 / 檔案', '做咩事', '輸出']):
    table.rows[0].cells[j].text = h
rows = [
    ('1', '資產核對 + CONFIG_D_LOCK', '核對 Config C 所有資產 hash，寫入鎖定文件（喺睇結果之前）', 'CONFIG_D_LOCK.md'),
    ('2', 'load_shared_assets()', '載入數據、scaler、21張圖、29延遲、500對時點', 'u_tr_s, u_te_s, graphs, K, pairs'),
    ('3', 'generate_win_b(seed)', '每個seed只生成一份Win+b，全部21張圖共用', 'Win (2048x1), b (2048,) + SHA256'),
    ('4', 'compute_combo()', '每張圖推進reservoir一次，計算H1/H2/H3', 'rmse_h3, rmse_h2, h1_gains, h1_nonlin'),
    ('5', 'atomic_write_json()', '原子寫入checkpoint（temp+rename），支援斷點續跑', 'config_d_checkpoint.json'),
    ('6', '驗證（3條路徑）', '空目錄/圖順序/中斷續跑，確認Win-b hash一致+metrics<=1e-6', 'VERIFICATION.json'),
    ('7', '正式批次 + 分析', '210組合重算 -> 統計 -> C/D並列表 -> 論文 -> ZIP', 'MANUSCRIPT_v5, ZIP, MANIFEST'),
]
for i, row in enumerate(rows):
    for j, val in enumerate(row):
        table.rows[i+1].cells[j].text = val
doc.add_paragraph('')

# Function descriptions
doc.add_heading('二、各編碼功能嘅廣東話說明', level=1)

def add_func(title, sections):
    doc.add_heading(title, level=2)
    for label, text in sections:
        p = doc.add_paragraph()
        p.add_run(label + ' ').bold = True
        p.add_run(text)

add_func('1. sha256_file(p)', [
    ('做咩事:', '讀一個檔案，逐塊（1MB）計SHA256 hash。如果檔案唔存在就回返"MISSING"。'),
    ('點解要呢個:', '成個實驗靠hash去核對「我哋用緊同一份資產」。每次續跑都要重新驗證圖矩陣、Win/b、鎖定文件嘅hash有冇變。如果hash唔對，就唔可以續跑，要重新開始。'),
    ('技術重點:', '用1MB chunk讀取，唔係一次過read成個檔案入memory。大檔案唔會爆memory。'),
])

add_func('2. array_hash(arr)', [
    ('做咩事:', '將一個numpy array嘅raw bytes直接計SHA256。呢個係驗證「同一個seed生成咗同一份Win/b」嘅核心工具。'),
    ('點解要呢個:', 'Config C嘅bug係每個圖各自抽RNG，所以21張圖有21份唔同嘅Win/b。Config D修正後，每個seed只抽一次。要證明「無論你點樣排圖嘅順序、點樣中斷續跑，生成出嚟嘅Win/b都係一模一样」，就要比對array嘅raw bytes hash。'),
    ('技術重點:', 'arr.tobytes()會將array轉做C-order bytes。只要RNG seed相同，numpy會生成完全相同嘅bytes，hash就相同。呢個係bit-level嘅驗證，唔係「差少少都得」。'),
])

add_func('3. generate_win_b(seed) — 核心修正', [
    ('做咩事:', '用np.random.default_rng(seed)生成一份Win（2048x1，N(0, 0.5)）同一份b（2048，N(0, 0.01)）。呢份Win+b係該seed嘅21張圖共用。'),
    ('點解要呢個:', '原協議要求「每個seed嘅所有圖共用同一份輸入映射」。Config C嘅run_followup.py寫咗 Win = rng.normal(...); b = rng.normal(...) 喺loop入面，即係每張圖都抽一次新嘅Win/b。Config D將呢兩行移到loop外面，只抽一次。'),
    ('關鍵設計:', 'RNG嘅調用順序決定咗生成出嚟嘅數值。只要seed相同，default_rng(seed)會生成同一條random stream，所以Win+b一定相同。呢個同圖嘅順序、checkpoint狀態完全獨立。'),
])

add_func('4. load_shared_assets()', [
    ('做咩事:', '一次過載入所有共享資產：Silverbox數據（U, Y）、scaler參數（由seed-7 MaleCNS checkpoint讀出）、21張圖矩陣（MaleCNS + 20 surrogates，由graph_cache讀出）、29個鎖定延遲（由LAG_SELECTION.csv讀出）、500對時點（由MATCHED_PAIRS.csv讀出）。'),
    ('點解要呢個:', '所有210個組合都要用同一份數據、同一個scaler、同一批圖、同一組延遲、同一組配對。將呢啲asset集中喺一個function入面載入，確保唔會出現「某幾個seed用咗唔同嘅數據」呢類問題。'),
    ('技術重點:', 'Scaler參數唔係重新fit，而係由已保存嘅seed-7 MaleCNS checkpoint直接讀出（scaler_u.mean_, scaler_u.scale_）。呢個確保所有seed用同一個標準化參數。圖矩陣由graph_cache（NPZ檔案）載入，唔係重新生成。'),
])

add_func('5. compute_combo(W, Win, b, ...) — 核心計算', [
    ('做咩事:', '對一張圖（W）用共用嘅Win+b推進reservoir，計出H1/H2/H3三個指標。呢個function被每個(seed, graph)組合調用一次。'),
    ('(a) 建立ESN:', '用W + Win + b + leak=0.5 建立reservoir。'),
    ('(b) 訓練:', '將u_tr_s（標準化咗嘅訓練輸入）由zero state推進，得到逐時狀態H。用H[200:]（warmup之後）fit一個Ridge(alpha=1)讀出器，目標係y_train[200:]。'),
    ('(c) 測試:', '由訓練尾部嘅state（h0 = H[-1]）開始，推進u_te_s，得到測試狀態H_te。用讀出器預測y_pred。'),
    ('(d) H3:', '計y_pred[50:]同y_te[50:]嘅RMSE（排除前50筆初始化）。'),
    ('(e) H2:', '對500對(a,b)時點，計(y_pred[a]-y_pred[b]) - (y_te[a]-y_te[b])嘅RMSE。驗證恰好500對全部有效。'),
    ('(f) H1:', '對每個鎖定延遲k，計兩個probe：baseline（u_t -> u_(t-k)）同state（[u_t, h_t] -> u_(t-k)）。G(k) = MSE_base - MSE_state。Config D修正：測試索引要求 t >= max(50, k)，唔可以跨段。'),
    ('(g) H1非線性敏感度:', '用polynomial degree 3嘅u_t作baseline（[1, u, u^2, u^3]），再比較「同基底」同「同基底+h_t」。'),
    ('點解要呢個:', '每個組合只需要推進reservoir一次（train + test），然後所有29個延遲共用同一份狀態。如果每個延遲都重新推進，計算量會多29倍。H1嘅核心問題係「h_t入面有冇u_t冇嘅歷史資訊」，所以probe嘅目標係u_(t-k)（過去輸入），唔係y_t。'),
    ('技術重點:', 'Ridge用閉式解((X^T X + alpha*I)^(-1) X^T y)，2048維x65K樣本大約1-2秒。PolynomialFeatures(degree=3)將1維u_t擴展做4維[1, u, u^2, u^3]，用嚟測試「如果baseline更flexible，state仲有冇額外gain」。'),
])

add_func('6. atomic_write_json(data, path)', [
    ('做咩事:', '將JSON data寫入檔案，但用「原子」方式：先寫入一個temp檔案，寫完先rename做目標檔案。如果中途crash，目標檔案唔會損壞。'),
    ('點解要呢個:', '210個組合要跑幾個鐘。如果喺寫checkpoint嘅時候斷電或者process被kill，用普通open("w")會寫到一半就損壞檔案，下次續跑就讀唔到。原子寫入確保：要嘛寫完整，要嘛完全冇改。'),
    ('技術重點:', '用tempfile.mkstemp喺同一個目錄建立temp檔（確保同目標檔喺同一個filesystem，rename先係atomic）。os.replace()喺POSIX系統上係atomic嘅（rename syscall）。如果中間出錯，temp檔會被清走，目標檔保持原樣。'),
])

add_func('7. main() — 主控流程', [
    ('做咩事:', '整個實驗嘅entry point。處理command-line參數（--verify, --seeds, --order），然後執行以下流程。'),
    ('流程:', '(1) 載入所有共享資產 -> (2) 決定要跑邊幾個seeds、圖嘅順序 -> (3) 讀取已有嘅checkpoint -> (4) 對每個seed生成共用Win+b並保存NPZ+SHA256 -> (5) 對每張圖：如果checkpoint已有就skip，否則調用compute_combo並原子寫入 -> (6) 每個seed完成後打印summary -> (7) 全部完成後保存CONFIG_D_RESULTS.json'),
    ('驗證模式:', '--verify 只跑seed 7 + 3張圖。可以用--order reversed改變圖順序。用於確認三條路徑（空目錄、反轉圖順序、中斷續跑）生成嘅Win/b hash完全一致，metrics差<=1e-6。'),
    ('續跑邏輯:', '開頭讀取config_d_checkpoint.json。每個combo_key（例如"s7_malecns"）如果已經存在就skip。所以無論你跑咗幾多次、中斷咗幾次，已完成嘅組合唔會重跑。'),
])

# Verification
doc.add_heading('三、技術驗證紀錄', level=1)
table2 = doc.add_table(rows=4, cols=4)
table2.style = 'Light Grid Accent 1'
for j, h in enumerate(['路徑', '條件', 'Win SHA (前12)', '結果']):
    table2.rows[0].cells[j].text = h
vrows = [
    ('A', '空目錄，正常圖順序', 'aaaf45702120', 'PASS — metrics匹配<=1e-6'),
    ('B', '空目錄，反轉圖順序', 'aaaf45702120', 'PASS — metrics匹配<=1e-6'),
    ('C', '中斷1組合後續跑', 'aaaf45702120', 'PASS — metrics匹配<=1e-6'),
]
for i, row in enumerate(vrows):
    for j, val in enumerate(row):
        table2.rows[i+1].cells[j].text = val

p = doc.add_paragraph()
p.add_run('結論: ').bold = True
p.add_run('三條路徑生成嘅Win+b hash完全相同（bit-level），證明Win/b生成獨立於圖順序同checkpoint狀態。所有per-combo metrics喺三條路徑之間差值<=1e-6（float64确定性）。')

# Results
doc.add_heading('四、主要結果（Config D）', level=1)
table3 = doc.add_table(rows=5, cols=5)
table3.style = 'Light Grid Accent 1'
for j, h in enumerate(['指標', 'Mean Delta', '95% CI', '方向一致', 'Sign test (p)']):
    table3.rows[0].cells[j].text = h
rrows = [
    ('H1 (解碼增益)', '+0.02844', '[+0.022, +0.034]', '10/10 +', '0.001953'),
    ('H1 非線性', '+0.0284', '[+0.022, +0.033]', '10/10 +', '0.001953'),
    ('H2 (配對RMSE)', '-0.844 mV', '[-1.088, -0.593]', '9/10 -', '-'),
    ('H3 (整段RMSE)', '-0.735 mV', '[-0.943, -0.532]', '10/10 -', '0.001953'),
]
for i, row in enumerate(rrows):
    for j, val in enumerate(row):
        table3.rows[i+1].cells[j].text = val

p = doc.add_paragraph()
p.add_run('解讀: ').bold = True
p.add_run('三項指標方向一致（全部有利MaleCNS）。H3最穩健（10/10，CI排除0）。H1效應量細（~3%精修）但方向一致。H2有1/10微幅翻轉（seed 3: +0.061 mV，喺noise範圍內）。')

# Reproduce
doc.add_heading('五、重跑命令', level=1)
code_block = [
    'cd /home/user/silverbox_memory_paired_d',
    'OMP_NUM_THREADS=8 python3 src/run_config_d.py --verify   # 技術檢查（3圖）',
    'OMP_NUM_THREADS=8 python3 src/run_config_d.py            # 正式批次（210組合）',
    '# 斷點續跑：直接再跑同一條命令，已完成嘅combo會自動skip',
]
for line in code_block:
    p = doc.add_paragraph()
    run = p.add_run(line)
    run.font.name = 'Courier New'
    run.font.size = Pt(10)

# Save
out_path = "/home/user/silverbox_memory_paired_d/CONFIG_D_CODE_WALKTHROUGH.docx"
doc.save(out_path)
print(f"Saved: {out_path} ({os.path.getsize(out_path)} bytes)")
