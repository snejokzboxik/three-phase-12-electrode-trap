# V10 — general monochromatic multipole model / общий мультипольный спектр

Start with `REPORT_RU.md` and `THEORY_RU.md`. The project extends V9 to arbitrary planar analytic single-frequency multipole spectra in a circular aperture. 130 configurations, 140800 full-RF and 51200 averaged integrations including numerical controls. The frozen threshold chi=0.244 was not refitted. Results are finite-horizon predictions, not a theorem about full RF stability.

## Materials

- `protocol.json`, `jobs.txt`, `starts.txt`, `starts_holdout.txt`: exact primary and holdout design.
- `summary.csv`, `individual_predictions.csv`: original 106-case analysis and predictions (256 starts).
- `holdout_summary.csv`, `holdout_predictions.csv`, `holdout_slow_summary.csv`, `final_summary.csv`: independent 512-start analysis; final_summary uses central analytic criterion or slow effective-domain integration according to field symmetry. `hybrid_err` is signed error in percentage points.
- `rf64/`, `rf128/`, `holdout128/`, `holdout_dop32/`: per-start RF outcomes. `slow16/`, `slow32/`, `holdout_slow32/`: per-start slow model outcomes. `integrator_control.csv`, `unit_validation.json`: numerical checks.
- `mixed_external/`: separate 24-spectrum campaign (both helicities at every spatial order), independently generated coefficients and starts. Its `slow_summary.csv` is the authoritative external prediction comparison.
- `figures/`: six publication-oriented figures, PDF/SVG/PNG; captions in `FIGURE_CAPTIONS_EN.md`.
- `provenance/`: V9 theory, protocol and original V3 FEM-coefficient source; archive hashes.
- C++ and Python sources, `reproduce.sh`, requirements, manifest. RF code has an AVX512 fast path and an AVX2-compatible fallback (GCC vector extension; requires x86 compiler with OpenMP). The independent DOP853 integration is fixed-step, not adaptive. Field and event code is shared with the Yoshida implementation; method independence is temporal only.

All retention values refer to 1000 RF periods and a standardized center-injection ensemble, not previously computed laboratory-frame ensembles. All data are simulation, not measurement. The V10 FEM comparison uses a preexisting symmetry-projected field; no new native mesh solve. Literature priority not established.
