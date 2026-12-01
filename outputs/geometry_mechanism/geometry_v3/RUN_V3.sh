#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
# Inputs are frozen; design.py and controls.py can regenerate scan/control arrays from sibling V2.
g++ -O3 -march=native -fopenmp rf_scan.cpp -o rf_scan
for block in '0 80' '80 160' '160 240' '240 303'; do ./rf_scan 64 $block; done
cp rf_scan controls/; (cd controls; ./rf_scan 64 0 24; ./rf_scan 128 0 24)
cp rf_scan holdout/; (cd holdout; ./rf_scan 128 0 6)
(cd cutoff; g++ -O3 -march=native -fopenmp rf96.cpp -o rf96; ./rf96 128 0 16)
python dop853_numba.py 16 0 2 10
python dop853_numba.py 16 1 3 11 4 5 6 7 8 9
python dop853_numba.py 64 0 2 10
python dop853_numba.py 64 1 3 11
python ablation_dop.py
python validate_dop.py
python analyze_v3.py
