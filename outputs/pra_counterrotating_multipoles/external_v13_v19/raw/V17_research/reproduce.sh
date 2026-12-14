#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
BIN=$(mktemp /tmp/v17-rf.XXXXXX); trap 'rm -f "$BIN"' EXIT
g++ -O3 -march=native -fopenmp code/rf_scan.cpp -o "$BIN"
python code/certificate.py
python code/quadrupole.py
python code/validate.py
run() { mkdir -p "data/$1"; "$BIN" "$2" "$3" "data/starts_$4.txt" "data/jobs_$5.txt" "data/$1" > "data/$1.log"; }
for s in 64 128 256; do run rf$s $s 10000 long long; done
for s in 128 256; do
  run rf100k$s $s 100000 100k long
  run target$s $s 25000 target target
  run weak$s $s 8000 weak weak
done
python code/analyze.py
