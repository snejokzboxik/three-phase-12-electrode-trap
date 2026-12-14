#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data/{rf32,rf64,rf128,dop64,wall64,wall128,holdout128} figures
flags=(-O3 -march=native -fopenmp -std=c++17)
if [[ ${PORTABLE:-0} == 1 ]] || ! grep -qw avx512f /proc/cpuinfo; then flags+=(-DPORTABLE); fi
python code/prepare.py
python code/build_reference.py
g++ "${flags[@]}" code/scan.cpp -o /tmp/v6_scan_reproduce
g++ "${flags[@]}" code/reference.cpp -o /tmp/v6_ref_reproduce
for h in 32 64 128; do /tmp/v6_scan_reproduce "$h" data/starts.txt data/jobs.txt "data/rf$h" > "data/run${h}_all.log"; done
/tmp/v6_ref_reproduce 64 data/starts.txt data/reference_jobs.txt data/dop64 > data/run_dop64.log
for h in 64 128; do FIXED_WALL=1 /tmp/v6_scan_reproduce "$h" data/starts.txt data/wall_jobs.txt "data/wall$h" > "data/run_wall$h.log"; done
touch data/done_wall
python code/analyze.py > data/analysis_log.txt
python code/holdout.py prepare
/tmp/v6_scan_reproduce 128 data/holdout_starts.txt data/holdout_jobs.txt data/holdout128 > data/run_holdout.log
python code/holdout.py > data/holdout_analysis.log
python code/validate.py
