#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python code/prepare.py
python code/fit.py
if [[ "${1:-}" == "--full" ]]; then
  BIN=$(mktemp /tmp/v18rf.XXXXXX); trap 'rm -f "$BIN"' EXIT
  g++ -O3 -march=native -fopenmp code/rf_scan.cpp -o "$BIN"
  for s in 128 256; do
    mkdir -p "data/new$s"
    "$BIN" "$s" 5000 data/new_starts.txt data/new_jobs.txt "data/new$s" > "data/new$s.log"
  done
fi
python code/evaluate.py
python code/audit_plot.py
