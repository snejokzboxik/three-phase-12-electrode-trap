#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset FIXED_WALL
python code/prepare.py
flags=(-O3 -march=native -fopenmp -std=c++17)
if [[ ${PORTABLE:-0} == 1 ]] || ! grep -qw avx512f /proc/cpuinfo; then flags+=(-DPORTABLE); fi
g++ "${flags[@]}" code/scan.cpp -o /tmp/v8scan
g++ "${flags[@]}" code/reference.cpp -o /tmp/v8ref
for i in 0 1; do /tmp/v8scan 128 data/discovery_$i.txt data/discovery_jobs_$i.txt data/e$i/discovery128 > data/e$i/discovery.log; done
python code/analyze.py select
for i in 0 1; do
 for h in 128 64; do /tmp/v8scan $h data/confirm_$i.txt data/confirm_jobs_$i.txt data/e$i/confirm$h > data/e$i/confirm$h.log; done
 /tmp/v8ref 64 data/confirm_$i.txt data/confirm_jobs_$i.txt data/e$i/dop64 > data/e$i/dop64.log
done
/tmp/v8scan 128 provenance/v7_starts_eta025.txt data/v7_jobs.txt data/v7_retro128 > data/v7_retro.log
python code/analyze.py report > data/analysis.log
python code/retro.py > data/retro.log
python code/plot.py
