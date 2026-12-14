#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python code/prepare.py
flags=(-O3 -march=native -fopenmp -std=c++17)
if [[ ${PORTABLE:-0} == 1 ]] || ! grep -qw avx512f /proc/cpuinfo; then flags+=(-DPORTABLE); fi
g++ "${flags[@]}" code/scan.cpp -o /tmp/v7scan
g++ "${flags[@]}" code/reference.cpp -o /tmp/v7ref
for e in 025 2; do
 for h in 64 128; do /tmp/v7scan $h data/starts_eta$e.txt data/jobs.txt data/eta$e/rf$h > data/eta$e/run$h.log; done
 /tmp/v7ref 64 data/starts_eta$e.txt data/reference_jobs.txt data/eta$e/dop64 > data/eta$e/ref.log
done
python code/analyze.py > data/analysis.log
python code/confirm.py prepare
for e in 025 2; do /tmp/v7scan 128 data/confirm_starts_eta$e.txt data/confirm_jobs_eta$e.txt data/eta$e/confirm128 > data/eta$e/confirm.log; done
python code/confirm.py > data/confirm_analysis.log
python code/validate.py > data/validation.log
python code/counterexample.py
