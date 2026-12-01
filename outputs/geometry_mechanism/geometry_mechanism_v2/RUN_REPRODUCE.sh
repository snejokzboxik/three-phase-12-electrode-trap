#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python fields.py
python prepare.py
g++ -O3 -march=native -fopenmp rf.cpp -o rf_geom
./rf_geom 64 0 58 > rf64.log
./rf_geom 128 0 36 > rf128.log
python average.py 0.5 $(seq 28 35) > avg05base.log
python average.py 0.25 $(seq 28 35) > avg025base.log
python average.py 0.5 $(seq 36 51) > avg05extra.log
python average.py 0.5 0 1 8 9 18 19 26 27 > avg05geom.log
python extend_geometry.py
./rf_geom 64 58 64 > rf64extra.log
./rf_geom 128 58 64 > rf128extra.log
python barriers.py
python summarize.py > summary.log
python dop_check.py
python validate.py
