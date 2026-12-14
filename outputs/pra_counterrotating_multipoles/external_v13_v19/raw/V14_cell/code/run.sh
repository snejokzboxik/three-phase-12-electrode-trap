#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
ids=3,5,131,78,102,103,147,167
g++ -O3 -march=native -fopenmp code/reference_scan.cpp -o /tmp/v14rf
g++ -O3 -march=native -fopenmp code/map.cpp -o /tmp/v14map
for s in 16 32 64 128 256; do mkdir -p data/rf$s; /tmp/v14rf $s 1000 data/starts_holdout.txt data/jobs_focus.txt data/rf$s; done
for z in '3 4' '4 2' '4 4' '4 8' '4 16'; do set -- $z; python code/map_prepare.py $1 $2 $ids; mkdir -p data/map_${1}_${2}; /tmp/v14map $1 $2 1000 data data/starts_holdout.txt data/jobs_focus.txt data/map_${1}_${2}; done
mkdir -p data/map_test; /tmp/v14map 4 4 1000 data data/starts_pilot.txt data/jobs_problem.txt data/map_test
python code/cell.py 3,5,131,78 65 32
for s in 8 16; do python code/solve.py 3,5,131,78 65 32 512 $s; done
python code/work_diagnostic.py
python code/analyze.py
