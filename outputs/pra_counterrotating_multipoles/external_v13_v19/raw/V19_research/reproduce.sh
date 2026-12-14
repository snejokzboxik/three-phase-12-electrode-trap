#!/bin/bash
set -e
cd "$(dirname "$0")"
python code/prepare.py
python code/prepare_balanced.py
g++ -O3 -march=native -fopenmp code/rf_scan.cpp -o /tmp/v19_rf
for s in 128 256; do
 mkdir -p data/new$s data/leading$s
 /tmp/v19_rf "$s" 5000 data/new_starts.txt data/new_jobs.txt data/new$s >data/new$s.log
 /tmp/v19_rf "$s" 5000 data/new_starts.txt data/leading_jobs.txt data/leading$s >data/leading$s.log
done
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/evaluate.py >data/evaluate.log
bash code/run_slow.sh
bash code/run_controls.sh
python code/compare_dynamic.py >data/dynamic.log
python code/validate.py
python code/plot.py
