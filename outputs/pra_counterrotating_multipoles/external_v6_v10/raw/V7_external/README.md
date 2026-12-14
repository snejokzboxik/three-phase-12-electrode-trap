# V7 external validation of the frozen V6 amplitude rule

Start with REPORT_RU.md and THEORY_RU.md. Original V6 report, theory and cross-validation coefficients are in provenance/. The exact frozen protocol is data/protocol.json. No χ* fit was performed in V7.

Data:
- scan_summary.csv: 288 nominal grid cells, RF and averaged results, convergence and paired intervals.
- frozen_rule_results.csv: 18 test regimes, predicted beta and grid choice, regrets and baselines.
- confirm_results.csv: 1024 new starts for selected cases; independent of initial V7 scan.
- independent_stepping.csv: fixed-step DOP853 tableau checks (not adaptive).
- metrics.json, confirm_metrics.json, unit_validation.json, replicates.csv, logs.
- eta025 and eta2 directories contain raw individual status and exit time, step controls, selected independent confirmation cases. File naming p_n_s_b.csv, s=0,1,2 for leading scales .5,1,2; b=10β. Pure p=5 baseline shared by (5,8) and (5,10), stored under (5,8). Status 0=exit, 1=retained to 1000 RF (censored), 2=initial outside, 3=numerical error. All IDs zero-based; 64 consecutive IDs per scramble in scan and 128 in confirmation. Starts files columns center x,y,vx/g_launch,vy/g_launch, already scaled by sqrt(eta). Phase 0.

Six figures in vector PDF/SVG and PNG. Fig06 is the key counterexample. Fig01 uses differing vertical scales by panel to resolve low-energy changes; stars are frozen rule, shaded regions pointwise intervals. Fig02 shows same-grid maxima (optimistic), Fig05 independently confirms selected points. No smooth interpolation beyond connecting measured grid nodes. Fig03 compares the gradient indicator and averaged measure with RF; Fig04 numerical checks.

## Reproduction
Linux, Python 3 numpy/pandas/scipy/matplotlib, g++ C++17 OpenMP. `bash run_all.sh` regenerates every result. AVX512 available on the computation host; `PORTABLE=1 bash run_all.sh` uses the inherited V6 portable fallback (not independently tested in V7). Original V6 kernels adapted by replacing template dispatch for new pairs; both kernels share launch convention and Hermite event detector. `code/validate.py` independently checks complex RHS and six adaptive reference exits. Preserve the archive before rerunning. SHA256SUMS.txt lists all delivered files except itself. No network access necessary. Environment recorded in environment.json.
