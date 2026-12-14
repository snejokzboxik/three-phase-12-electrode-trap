#!/bin/bash
set -e
cd "$(dirname "$0")/.."
for d in v17_long new_mixed new_leading v10_holdout mixed_external v10; do
 p=data/slow/$d; T=1000; [[ "$d" =~ ^(v17_long|new_) ]] && T=5000
 for tag in m1_16 m1_32grid201; do
  steps=32; grid=201; [[ $tag == m1_16 ]] && { steps=16; grid=401; }
  dest=$p/$tag; mkdir -p "$dest"; ln -sfn ../grid$grid "$dest/grid"
  /tmp/v19_slow "$steps" "$T" "$p/starts.txt" "$p/jobs.txt" "$dest" 1 > "$dest/run.log"
 done
 if [[ "$d" =~ ^(v17_long|new_) ]]; then
  dest=$p/m0_16; mkdir -p "$dest"; ln -sfn ../grid401 "$dest/grid"
  /tmp/v19_slow 16 "$T" "$p/starts.txt" "$p/jobs.txt" "$dest" 0 > "$dest/run.log"
 fi
 done
