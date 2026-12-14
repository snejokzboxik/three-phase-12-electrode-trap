#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python code/build.py
g++ -O3 -march=native -fopenmp code/unified.cpp -o /tmp/v12_unified
g++ -O3 -march=native -fopenmp code/reference_scan.cpp -o /tmp/v12_ref
python code/prepare.py jobs_focus.txt 2 4 8 16 32 64 128
for n in 2 4 8 16 32 64 128; do
 mkdir -p data/run_$n
 /tmp/v12_unified "$n" 1000 data/starts_focus.txt data/jobs_focus.txt data/run_$n data/matrices_$n
 done
for n in 8 16 32 64; do
 mkdir -p data/ref_$n
 /tmp/v12_ref "$n" 1000 data/starts_focus.txt data/jobs_focus.txt data/ref_$n
 done
python code/prepare.py jobs_all.txt 16
for group in history mixed new; do
 mkdir -p data/all_16_$group
 /tmp/v12_unified 16 1000 data/starts_$group.txt data/jobs_$group.txt data/all_16_$group data/matrices_16
 done
python code/analyze.py
python code/resolvent.py
python code/direct_validation.py
python code/plot.py
