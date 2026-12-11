The three packages that most directly produce the headline numbers:
1. silverbox_memory_paired_d → Abstract (1.60%, 29.2%), §4.5 (all H1/H2/H3 + MC)
2. exp03_repro → §4.1–4.3 (N001–N040, Table 2, Figs 8–13), protocol
3. exp03m_quant → §4.4 (8-bit MAE)

**§4.5 Config D (H1/H2/H3 paired)**
• Numbers in text: +0.02844 (H1, 10/10), −0.844 mV (H2, 9/10), −0.7351 mV / 45.215 vs 45.951 (H3, 10/10), 1.60%
• Source data file(s) in bundle: silverbox_memory_paired_d/results/H1_BY_SEED_GRAPH_LAG.csv, H2_BY_SEED_GRAPH.csv, H3_BY_SEED_GRAPH.csv, PAIRED_TABLE_C_D.csv, CONFIG_D_RESULTS.json

**§4.5 Three-path check**
• Numbers in text: identical hashes, 1e-10 agreement
• Source data file(s) in bundle: silverbox_memory_paired_d/results/VERIFICATION.json, config_d_checkpoint.json

**§4.5 IID MC (Figure 16)**
• Numbers in text: 210 combos, 21,000 delay obs, MC 3.947 vs 3.055, +29.2%
• Source data file(s) in bundle: silverbox_memory_paired_d/results/CONFIG_D_RESULTS.json (MC section)

**§4.5 Silverbox raw data**
• Numbers in text: 131,072 samples @ 610.35 Hz, 21,638 test samples
• Source data file(s) in bundle: silverbox_memory_test/results/MATCHED_PAIRS.csv, graph_cache/surr_7000–7019.npz (20 surrogates), EXPERIMENT_full.json

**§4.4 8-bit Silverbox**
• Numbers in text: MAE 0.001285/0.002086/0.002819 V, −2 µV contrast
• Source data file(s) in bundle: exp03m_quant/results/

**§4.4 Historical seed-7**
• Numbers in text: 44.68/45.81 mV multisine, 44.44/45.37 mV arrow
• Source data file(s) in bundle: silverbox_memory_test/results/ (EXPERIMENT_full.json)

**§4.1–4.3 N001–N040**
• Numbers in text: Table 2, all Δ values, CIs
• Source data file(s) in bundle: exp03_repro/evidence/result.json, catalog_N40.json, PREREGISTRATION_LOCK.json, CLAIM_GATE_SUMMARY.json

**§4.3 N039/N040 locked**
• Numbers in text: NRMSE 0.61357/0.61913, Δ=0.00556; MG 0.01066
• Source data file(s) in bundle: exp03_repro/evidence/N039/, N040/ (result.json per seed)

**§4.2 Structural (Fig 12)**
• Numbers in text: reciprocity 0.449/0.081, transitivity, SR 4841/1895
• Source data file(s) in bundle: exp03_repro/evidence/result.json + correction_v1/results/

**Protocol/Code**
• Numbers in text: Algorithm 1, SHA-256 lock, freeze_preregistration()
• Source data file(s) in bundle: exp03_repro/LOCKED_PROTOCOL.json, src/, scripts/
