#!/usr/bin/env bash
# Config D: verify 3-path determinism, then full batch (resumable).
cd "$(dirname "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=8
echo "== technical check (3 paths) =="
python3 src/run_config_d.py --verify || { echo "VERIFY FAIL - do not run batch"; exit 1; }
echo "== full batch (210 combos, resumable) =="
python3 src/run_config_d.py
