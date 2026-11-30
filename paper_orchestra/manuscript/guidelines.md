# Physical Review E Regular Article working template

Checked on 2026-11-29. Prepare an English-language numerical physics manuscript using REVTeX 4.2 and the `aps,pre,reprint` options in template.tex. This is a project-specific scaffold built with the APS class, not an official journal-issued template or an acceptance assessment.

## Publisher requirements and official sources

PRE's scope includes nonlinear dynamics and computational physics. Regular Articles have no journal-imposed length limit; do not apply a Letter limit to this manuscript. APS provides REVTeX for manuscript preparation. Supply a data-availability statement. Authors retain responsibility for the content and must disclose substantive AI use under the current APS policy; do not list an AI system as an author.

- [PRE scope](https://journals.aps.org/pre/about)
- [PRE author instructions](https://journals.aps.org/pre/authors)
- [REVTeX](https://journals.aps.org/revtex)
- [APS length guide](https://journals.aps.org/authors/length-guide)

Recheck submission policies before an actual submission. This package does not specify publication fees, licenses or an author agreement.

## Local drafting recommendations

The following are editorial choices for this project, not additional APS requirements. Aim for roughly 6000-8500 main-text words and six to eight main figures, adjusting to the science. Prefer a concise abstract, approximately 180-220 words, with the central result and its conditions. These are flexible drafting targets. Do not remove necessary limitations to hit them.

Lead with one connected question: how voltage assignment and time-dependent drive control confinement and motion in the same twelve-electrode geometry. Integrate relevant literature into the introduction and the theory discussion. Do not reproduce the internal six-stage chronology or claim novelty from code completion.

Use the section order in template.tex as a scaffold; combine sections when this improves the argument. Appendices or supplemental material can hold extended filtering details, solver audits and sensitivity plots. State numerical methods where they are needed to assess a result.

## Content authority

Use raw_materials/experimental_log.md as the numerical authority, with supporting_data and claim_ledger.json as verification sources. The input file is a simulation log, not a laboratory experimental record. Use idea_sparse.md for scope and theory. A literature agent may add verified citations and context; it must not replace supplied measurements with invented data or reinterpret an unmet criterion as passed.

Keep these distinctions explicit:

- R=ABCABC, S=standing sine-quadrature control, D=alternating antiphase dodecapole. Historical field A/B/C is a different naming scheme from effective approximations B/F/I.
- Harmonic order 4 (R/S) and 6 (D) gives leading powers r^6 and r^10. Twelve electrodes alone do not determine leading multipole order.
- Fixed-peak, leading-field-matched and full-field-matched comparisons are different protocols. Matching at one radius is not equality of the entire potential.
- Ensemble launches are identical instantaneous physical states. Control studies use leading-order slow/micromotion-matched states. They are not the same ensemble.
- Primary angular accuracy failed in 13/17 transitions. The successful paired angular diagnostic is explicitly secondary and uses each model's own stationary control.
- The AM energy metric is not temperature, entropy or exact RF energy. A reduced single-orbit energy does not establish ensemble cooling.
- U/f=constant preserves the leading frozen pseudopotential; it does not preserve the exact dynamics. Common AM changes its scale, not an independently tunable normalized shape.
- Retention to a finite horizon, or absence of exits in selected trajectories, is not infinite stability or full 3D confinement.

Do not transfer results from quadrupole-assisted mass-filter studies to these pure R/S/D conditions. Do not silently discard an unfavorable phase, longer-pulse sign reversal, grid-sensitive outcome or model failure.

## Mathematics and units

Define chi(t)=chi_0+integral Omega dt, Omega=2*pi*f, U as peak electrode amplitude, and distinguish potential energy Psi from psi=Psi/m. Distinguish reference cycles f_ref*t from accumulated carrier cycles integral f dt. Give mass in u, charge explicitly, voltage in V, frequency in Hz or kHz, radii in mm, and angular slopes in rad/s. Define the measured full signed slow period T; do not substitute a half radial period.

State the adiabatic action assumption when using a proportional to (Omega/U)^(1/n). Do not imply exact energy conservation during a driven pulse. Define parameter derivatives at fixed position in the effective model. Use an explicitly specified commutator convention.

Use amsmath equation/align environments, label equations that are cited, and use bm for vectors where helpful. Avoid eqnarray. Keep prose, equations and labels readable at normal REVTeX size; do not shrink whole pages to solve overflow.

## Tables and uncertainty

Retain denominators, independent scramble counts, horizons, phase and normalization in ensemble captions. The primary matched ensemble has 2048 states per scheme; the original equal-peak ensemble has 1024. Use the first four matched scrambles for strict paired comparisons with the original ensemble or leading-mode ablations.

Write percentage-point differences as such. Distinguish replica Student-t confidence intervals from deterministic mesh differences, filter-window sensitivity and practical acceptance thresholds. The confidence intervals do not include FEM systematic error or guarantee simultaneous coverage of every panel. Zero observed discrepancies on a finite subset do not imply zero error probability.

Use table/table* and REVTeX ruledtabular. Preserve meaningful significant digits and avoid unsupported numerical precision. Include a complete method description and source data in supplementary material or the data statement rather than in every main-text table.

## Figures

Use existing files from figures/info.json, with the supplied captions as a source of definitions and scope. The JSON is a list of objects with at least name and caption, exactly as the current PaperOrchestra section writer expects. Do not use the plotting agent for this package.

Use figure for compact images and figure* for the wide multi-panel plots. Use width=\columnwidth or \textwidth; preserve aspect ratio. Insert \label after \caption and refer to each figure in the text. Use the packaged PNG for the multimodal writer; PDF alternatives are supplied for vector-origin geometry and plot preservation. Converting a raster PNG to PDF does not turn it into vector data. Do not redraw or smooth the discrete AM map into an unmeasured continuous resonance boundary.

Figure 1 is a schematic assembled from the saved geometry; the grounded 25 mm boundary is outside its displayed window. Other figures are copies of completed research outputs. Their selection and captions do not constitute new trajectory calculations. Keep uncertainty-bar definitions in captions. Supporting figures prefixed S are optional and must not crowd out limitations in the main text.

## References

The seed references.bib is verified metadata, not a complete review. Literature synthesis must verify the existence and relevance of every added reference. Include paper titles and DOIs where available, use \cite{key}, and let REVTeX choose numerical citation order. Do not invent BibTeX entries or leave question-mark citations. The pipeline may replace references.bib; retain and reverify the seed works when constructing the resulting citation map.

Avoid claiming first observation of the general ponderomotive Lorentz force or a Coriolis-like force in the inertial frame. Those mechanisms have prior literature. Establish any narrower novelty only after comparison with relevant multipole, modulation and averaging studies.

## Author-controlled completion

The template intentionally has no fabricated author list, affiliations, funding, repository DOI or final AI-use statement. Fill these only from verified author information. A proposed data statement must accurately separate available source/tables/checkpoints from large RF NPZ arrays kept locally. Do not assert that all raw data are public merely because a GitHub project exists. Record actual tools used if drafting an AI disclosure; PaperOrchestra and Codex CLI have now been used for outlining, literature discovery and drafting. The final authors must verify the disclosure before submission.

Before considering the generated draft complete, check all reported numbers against the log, all cited sources against their originals, and every rendered page for clipped equations, unreadable panels and undefined references. The accompanying layout preview is a typesetting check, not a completed research manuscript.


## Continuation instructions, 2026-11-30

The literature discovery stage was interrupted by the Codex account limit. Use only the curated citation keys below; do not invent missing citation candidates from the outline. The outline is a planning aid, while the simulation log fixes all numbers. Write all sections, including the introduction, into the supplied empty template. Aim for approximately 6000 main-text words with useful appendices; preserve all eight prepared main figures. No new web search or simulations are needed for this drafting call.

Make the novelty modest and specific: known field synthesis and known ponderomotive magnetic forces are context. The contribution tested here is normalization-dependent finite-time retention, higher-mode ablations, compensated-drive response, and a quantitative demonstration of the limits of a truncated effective model. Do not claim priority for a twelve-electrode multipole or a rotating RF trap. Distinguish our transverse single-particle model from experimental quadrupole traps.

Common AM scales the leading frozen potential, without independently changing its normalized shape. Preserve the 4/17 primary angular successes and label the 17/17 paired diagnostic secondary. Do not claim ensemble cooling, infinite stability or chirp-enhanced ensemble capture. Do not include fake author information, an unverified public data deposition, or claims of author approval. The accompanying package contains selected tables and inputs; large RF arrays remain local.

The following are editorial source-scope notes, not abstracts or full-text reproductions:

Paul1990: RF-trapping background; do not transfer quadrupole stability boundaries to our higher multipoles.

Rahav2003: High-frequency averaging, slow/fast coordinate separation and higher-order terms are established theory.

KirillovLevi2017: An inertial-frame Coriolis-like force for a rotating saddle is prior work.

CoxLevi2017: The general magnetic-like term from rapidly periodic potentials is prior work; arXiv:1707.04970, revised 2020. Our slowly varying-parameter truncation is not their full theorem.

Wester2009: Review of multipole effective potentials and their assumptions; cooling requires additional physics.

Hasegawa2005: Rotating quadrupole RF confinement is established prior work; distinguish its leading order from the present octupole-leading field.

Park2026: Published 5 November 2026. Experimental rotating quadrupole confinement in an eight-rod apparatus and loss reduction at matched central confinement are prior results. Do not claim either as new here.

Boerboom1995: The institutional repository abstract explicitly describes twelve standard rod-voltage distributions in a dodecapole constellation and their multipole expansions. Voltage-pattern-dependent fields in twelve rods are established prior work. Only this abstract-level scope was checked.

Konenkov2010: Publisher text discusses spatial harmonics of round-electrode multipoles. Do not claim first identification of electrode-shape harmonics or assume our rods are optimized.

Rugar1991: A general classical parametric-excitation context, not an ion-trap cooling benchmark or evidence for our pulse parameters.

Kruskal1962: General asymptotic and adiabatic-invariant context. Derive the radial action scaling for the stated power-law potential and specify its assumptions.

Hairer1993: DOP853 algorithm reference; official author software page specifies order 8(5,3) and seventh-order dense output: https://unige.ch/~hairer/software .

Owen1997: Scrambled-net integration background; do not replace replicate-level uncertainty by independent-point binomial intervals. Publisher metadata and abstract checked: https://doi.org/10.1137/S0036142994277468 .
