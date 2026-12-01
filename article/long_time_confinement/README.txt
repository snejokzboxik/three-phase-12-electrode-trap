Focused manuscript: long-time confinement in one twelve-electrode RF geometry

Additional calculations integrated on 2026-12-01:
  docs/GEOMETRY_MECHANISM_RESULTS_RU.md (results, scope and limitations)
  outputs/geometry_mechanism/README_RU.md (V2/V3 data, code and figures)
These supplied archives extend the micromotion/geometry mechanism and add
parameter maps and equal-voltage controls at 1000 RF. They are separate from
the long-time production ensemble below. The LaTeX/PDF/Overleaf packages have
not been revised to incorporate them. Verify the import from repository root:
  python -X utf8 -B scripts/verify_geometry_mechanism_data.py

The old PaperOrchestra manuscript and its unrelated studies are preserved.
This package was prepared directly with Codex; no PaperOrchestra model/API
generation was used for the revision. The existing Python venv is used only
as an installed PDF-rendering environment.

Portable LaTeX build (pdfLaTeX + BibTeX; TeX Live 2026 used here):
  pdflatex manuscript.tex
  bibtex manuscript
  pdflatex manuscript.tex
  pdflatex manuscript.tex
  pdflatex supplementary.tex
  pdflatex supplementary.tex

No external model, API key, network access, Python, or FEM runtime is needed
to compile these documents. All figures are supplied as vector PDFs.

Repository commands (run from repository root; scientific Python with
NumPy/SciPy/Matplotlib and the tested compiled backend is required):
  python -X utf8 -B scripts/analyze_long_time_confinement.py
  python -X utf8 -B scripts/plot_long_time_confinement.py
  python -X utf8 -B scripts/export_long_time_manuscript.py --pack-data
  python -X utf8 -B scripts/build_long_time_manuscript.py

The last command needs PyMuPDF + Pillow and TeX Live; the already installed
paper_orchestra/.venv/Scripts/python.exe can run it without any model call.
The first three use the scientific Python environment (C:/Python314 here).
The raw per-trajectory JSONs are in outputs/long_time_confinement/v1/checkpoints.zip.
After a fresh clone, extract that ZIP into its containing v1 directory before
running the analysis. CSV outcomes and all frozen run configs are also shared.
Analysis may read FEM harmonic coefficients; their existing repository paths
must remain present. The portable Overleaf package already has the resulting
numbers/tables/figures and does not depend on those paths.

Production and controls (already completed and checkpointed):
  python -X utf8 -B scripts/run_long_time_confinement.py --study matched --horizon 100000 --workers 6
  python -X utf8 -B scripts/run_long_time_confinement.py --study ablation --horizon 1000 --workers 2
  python -X utf8 -B scripts/run_long_time_confinement.py --study coupling --horizon 1000 --workers 2
  python -X utf8 -B scripts/run_long_time_confinement.py --study validation --horizon 100000 --max-step 0.015625 --workers 2
  python -X utf8 -B scripts/run_long_time_confinement.py --study validation --mesh 35 --horizon 100000 --workers 2
  python -X utf8 -B scripts/validate_long_time_native.py

Frozen configs intentionally reject changed solver/code/input hashes. They are
not a general-purpose cross-platform scheduler. For independent new runs,
use a separate study BASE/output directory and preserve the recorded configs.
The compiled DLL is a local Windows artifact excluded from Git. Its retained
source is src/three_phase_trap/native/dop853_n48.cpp and its exact numerical
tableau/build command are in outputs/article_control_study/v6/build/. Rebuild
the platform library with that recorded command; do not overwrite frozen
scientific results or claim a new compiler produced the historical DLL hash.
The legacy build script verifies a frozen build; it does not recreate a
missing frozen binary after a clone. Numeric-data/figure/LaTeX reproduction
does not require reintegrating any trajectory.

Scientific limitations to retain when editing:
- D at 755.66 V is a local-intensity reference, not an optimized dodecapole.
- The archive D voltage contrast uses 1747 vs 1171 survivors (one backend).
- Figure 4a R is new DOP853; Figure 4b R is equal-voltage Yoshida-32.
  Both end at 1766, but four final fates differ; late losses are 9/1775 vs 10/1776.
  See scripts/review_confinement_controls.py and the review_controls/ outputs.
- Long-time primary estimates describe the specified complete N48 field model.
- Rare boundary outcomes can change between N48 and native P4 and between meshes.
- Equal-250-V survival remains a qualified Yoshida-32 archival control.
- No positive infinite-time plateau, general chaos mechanism or universal R>D
  advantage is established.

Before actual journal submission, authors must supply/approve their names,
affiliations, correspondence details, funding/COI, contributions and AI-use
disclosure. These have not been invented. The neutral compact PDF is not a
promise of compliance with every journal's reviewer-template font/format rules.
No manuscript has been submitted to a journal.
