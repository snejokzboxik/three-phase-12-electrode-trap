#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
mkdir -p build
for x in scan dop853_fixed slow_v11 higher; do "${CXX:-g++}" -O3 -march=native -fopenmp "code/$x.cpp" -o "build/$x"; done
python code/floquet.py
python code/validate_theory.py
for d in rf64 rf128 rf_dop slow_history slow_mixed slow_new slow_control higher_history higher_mixed higher_new higher_control focus_rf64 focus_rf128 focus_slow focus_higher; do mkdir -p "data/$d"; done
build/scan 64 1000 data/starts_new.txt data/jobs_new.txt data/rf64 >data/log_rf64.txt
build/scan 128 1000 data/starts_new.txt data/jobs_controls.txt data/rf128 >data/log_rf128.txt
build/dop853_fixed 32 1000 data/starts_new.txt data/jobs_controls.txt data/rf_dop >data/log_dop.txt
for s in history mixed new; do
 build/slow_v11 8 1000 data/starts_$s.txt data/jobs_$s.txt data/slow_$s data/floquet_threshold.txt >data/log_slow_$s.txt
 build/higher 8 1000 data/starts_$s.txt data/jobs_$s.txt data/higher_$s data/floquet_threshold.txt >data/log_higher_$s.txt
done
build/slow_v11 16 1000 data/starts_new.txt data/jobs_controls.txt data/slow_control data/floquet_threshold.txt >data/log_slow_control.txt
build/higher 16 1000 data/starts_new.txt data/jobs_controls.txt data/higher_control data/floquet_threshold.txt >data/log_higher_control.txt
build/scan 64 1000 data/starts_focus.txt data/jobs_focus.txt data/focus_rf64 >data/log_focus_rf64.txt
build/scan 128 1000 data/starts_focus.txt data/jobs_focus.txt data/focus_rf128 >data/log_focus_rf128.txt
build/slow_v11 8 1000 data/starts_focus.txt data/jobs_focus.txt data/focus_slow data/floquet_threshold.txt >data/log_focus_slow.txt
build/higher 8 1000 data/starts_focus.txt data/jobs_focus.txt data/focus_higher data/floquet_threshold.txt >data/log_focus_higher.txt
python code/final_analysis.py >data/analysis_stdout.txt
python code/exact_quad.py >data/log_quad.txt
python code/hybrid.py >data/hybrid_stdout.txt
python code/plot.py
python code/audit.py
