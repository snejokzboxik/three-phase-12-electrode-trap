# Counter-rotating multipoles: author-review source release

The 6 December V6--V19 data integration is documented in
`docs/PRA_NEW_DATA_MERGE2_REPORT_RU.md` at the repository root.
`refinement_results.tex` is a new reviewed integration fragment for the next
revision, with the calibrated micromotion model and independently checked
transfer results. It is not included in the frozen V5 main/supplement release.
The source package, compiled PDFs and their original manifests remain V5.

Main document: `main.tex`. Separate Supplemental Material: `supplementary.tex`.
Both use REVTeX 4.2 (PRA). Select either as the main document in Overleaf;
compiler: pdfLaTeX, bibliography: BibTeX. TeX Live 2026 was used locally.

```text
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex

pdflatex supplementary.tex
bibtex supplementary
pdflatex supplementary.tex
pdflatex supplementary.tex
```

The seven figures have PDF, SVG and PNG versions. LaTeX uses only PDF.
`FIGURE_MANIFEST.csv` lists the exact figure paths, source keys and hashes;
`FIGURE_CAPTIONS_EN.md` is a short caption inventory. Full publication
captions, including their scientific qualifications, are in the TeX files.
Numbers are generated in `numbers.tex`; `data/numbers_provenance.json`
records unrounded values, source fields and formatting precision.

The `data` directory contains the complete analyzed case matrices and
qualified contrasts for the synthetic series, all individual ablation
outcomes, geometry controls, M3 diagnostics and finite-time survival.
The data distinguish continuous averaged measure, sampled blocked fraction,
centre events, reconstructed lab events and full RF first exits.
The repository retains the much larger raw trajectory/FEM archives and
executable provenance; the portable TeX package does not duplicate them.

Scientific scope is defined by `claims_audit.csv` and `LIMITATIONS.md` in
the exported package. No unknown is counted as a physical loss; no claim
of permanent trapping, universal RF improvement or R-over-D superiority
is made. Three required literature items were available only as abstracts
in the targeted review. The title and scope do not assert world priority.

Author names, affiliations and acknowledgments were not supplied in the
previous source and are intentionally not invented. This is a complete
numerical author-review manuscript, not a journal submission. Authorship,
significance and submission decisions remain with the authors.

## Reproduce from the research repository

Run the following from the repository root, using the existing scientific
Python and bundled document Python. The scientific environment needs
NumPy/SciPy/Matplotlib/Pillow; the document environment needs pypdf/Pillow,
Poppler and a TeX Live installation. The frozen B--G data are required for
regeneration. Compiling this portable TeX package needs no external data.

```powershell
C:/Python314/python.exe -X utf8 -B scripts/pra_counterrotating_multipoles/prepare_manuscript_data.py
& 'C:/Users/markf/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' -B scripts/pra_counterrotating_multipoles/build_manuscript.py
& 'C:/Users/markf/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' -B scripts/pra_counterrotating_multipoles/package_manuscript.py
& 'C:/Users/markf/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe' -B scripts/pra_counterrotating_multipoles/package_manuscript.py --verify
```

All stages A--G have separate immutable manifests. H verifies only its
used scientific inputs against those manifests; it does not rerun RF/FEM.
The visual-review record covers every page of the final main and supplement,
plus the generated figures in color and grayscale. Regenerating a figure
can change embedded timestamps, so a new release must rebuild its manifest.
