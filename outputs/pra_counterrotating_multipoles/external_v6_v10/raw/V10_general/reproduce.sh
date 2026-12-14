#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python prepare.py
python prepare_holdout.py
CXX=${CXX:-g++}
for x in scan slow dop853_fixed; do "$CXX" -O3 -march=native -fopenmp "$x.cpp" -o "$x"; done
mkdir -p rf64 rf128 slow16 slow32 holdout128 holdout_slow32 holdout_dop32
./scan 64 1000 starts.txt jobs.txt rf64 >log64.txt
./scan 128 1000 starts.txt jobs.txt rf128 >log128.txt
./slow 16 1000 starts.txt jobs.txt slow16
./slow 32 1000 starts.txt jobs.txt slow32
./scan 128 1000 starts_holdout.txt jobs.txt holdout128 >log_holdout.txt
./slow 32 1000 starts_holdout.txt jobs.txt holdout_slow32
./dop853_fixed 32 1000 starts_holdout.txt jobs_dop.txt holdout_dop32 >log_dop.txt
python analyze.py
python analyze_holdout.py
python integrator_summary.py
(
 cd mixed_external
 python prepare.py
 mkdir -p rf64 rf128 slow16 slow32
 ../scan 64 1000 starts.txt jobs.txt rf64 >log64.txt
 ../scan 128 1000 starts.txt jobs.txt rf128 >log128.txt
 ../slow 16 1000 starts.txt jobs.txt slow16
 ../slow 32 1000 starts.txt jobs.txt slow32
 python analyze.py
)
python summarize_slow.py
python validate.py
python plot.py
python audit.py
