#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
python code/starts.py
python code/target_starts.py
g++ -O3 -march=native -fopenmp code/snapshot.cpp -o /tmp/v15_snapshot_$$
exe=/tmp/v15_snapshot_$$
trap 'rm -f "$exe"' EXIT
for name in train test; do
 for steps in 128 256; do
  mkdir -p data/${name}${steps}
  /usr/bin/time -p "$exe" "$steps" 1000 data/starts_${name}.txt data/jobs.txt data/${name}${steps} >data/${name}${steps}.log 2>&1
 done
done
for name in cold outer_hot hard_ring; do
 mkdir -p data/direct_${name}
 /usr/bin/time -p "$exe" 256 1000 data/starts_direct_${name}.txt data/jobs.txt data/direct_${name} >data/direct_${name}.log 2>&1
done
python code/analyze.py >data/analysis.log
python code/direct_analysis.py >data/direct_analysis.log
python code/operator_model.py train
python code/operator_model.py validate
python code/plot.py
