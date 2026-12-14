#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset FIXED_WALL EXTENDED
flags=(-O3 -march=native -fopenmp -std=c++17)
if [[ ${PORTABLE:-0} == 1 ]] || ! grep -qw avx512f /proc/cpuinfo; then flags+=(-DPORTABLE); fi
bin=$(mktemp -d); trap 'rm -rf "$bin"' EXIT
g++ "${flags[@]}" code/scan.cpp -o "$bin/scan"
g++ "${flags[@]}" code/reference.cpp -o "$bin/ref"
g++ "${flags[@]}" code/aperture_control.cpp -o "$bin/boundary"
python code/prepare.py
for i in 0 1; do "$bin/scan" 64 data/discovery_$i.txt data/discovery_jobs_$i.txt data/e$i/discovery64 > data/e$i/discovery.log; done
python code/select.py
for i in 0 1; do
 for h in 128 64; do "$bin/scan" $h data/confirm_$i.txt data/confirm_jobs_$i.txt data/e$i/confirm$h > data/e$i/confirm$h.log; done
 "$bin/ref" 64 data/confirm_$i.txt data/confirm_jobs_$i.txt data/e$i/dop64 > data/e$i/dop64.log
done
python code/analyze.py > data/analysis.log
python code/retrospective.py > data/retro.log
python code/combined_retro.py > data/combined_retro.log
python code/aperture_control.py prepare
for i in 0 1 2; do
 for h in 128 64; do
  suf=''; [[ "$h" = 64 ]] && suf=64
  "$bin/boundary" $h data/boundary/starts_$i.txt data/boundary/jobs_$i.txt data/boundary/$i/standard$suf > data/boundary/$i/standard$suf.log
  EXTENDED=1 "$bin/boundary" $h data/boundary/starts_$i.txt data/boundary/jobs_$i.txt data/boundary/$i/extended$suf > data/boundary/$i/extended$suf.log
 done
done
python code/aperture_control.py report > data/boundary/analysis.log
python code/orbit_diagnostics.py > data/boundary/orbits.log
python code/local_test.py prepare
for i in 0 1; do
 for h in 128 64; do "$bin/scan" $h data/local_test/starts_$i.txt data/local_test/jobs_$i.txt data/local_test/e$i/y$h > data/local_test/e$i/y$h.log; done
 "$bin/ref" 64 data/local_test/starts_$i.txt data/local_test/jobs_$i.txt data/local_test/e$i/dop64 > data/local_test/e$i/dop64.log
done
python code/local_test.py report > data/local_test/analysis.log
python code/validate_model.py
python code/plot.py
