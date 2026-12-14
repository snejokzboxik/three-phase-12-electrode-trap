#!/bin/bash
set -e
cd "$(dirname "$0")/.."
g++ -O3 -march=native -fopenmp code/slow.cpp -o /tmp/v19_slow
python code/slow_prepare.py
for d in v17_long new_mixed new_leading v10_holdout mixed_external v10; do
 p=data/slow/$d; T=1000; [[ "$d" =~ ^(v17_long|new_) ]] && T=5000
 for mode in 1 0; do
  if [[ $mode == 0 && ! "$d" =~ ^(v17_long|new_) ]]; then continue; fi
  dest=$p/m${mode}_32; mkdir -p "$dest"; ln -sfn ../grid401 "$dest/grid"
  /tmp/v19_slow 32 "$T" "$p/starts.txt" "$p/jobs.txt" "$dest" "$mode" > "$dest/run.log"
 done
 done
