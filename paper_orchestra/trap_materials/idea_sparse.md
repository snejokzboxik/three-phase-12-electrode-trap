# Confinement and dynamical control in a twelve-electrode radio-frequency trap

Prepare an English-language computational physics Regular Article using the accompanying experimental_log.md, verified figures, and Physical Review E template. The study is numerical and theoretical; the word "experimental" in the input filename is a PaperOrchestra convention. No laboratory experiment has been performed. The central question is how the voltage assignment to the same twelve electrodes changes finite-time transverse confinement, and how amplitude modulation and a continuous frequency sweep control motion within that confinement.

## Physical system and terminology

Twelve identical circular electrode cross sections are centered at theta_j=2*pi*j/12, j=0,...,11. Their orbit radius is 10 mm, their individual radius is 1.5 mm, and the computational grounded outer boundary is at 25 mm. The absorbing diagnostic aperture is r=8 mm; it is a chosen outcome boundary, not an electrode surface. Electrode surfaces start at 8.5 mm from the center. The model is two-dimensional and concerns transverse motion. It does not establish axial or three-dimensional trapping.

Use the following labels consistently:

- R: the three-phase sequence ABCABCABCABC. Electrode groups A, B, C are driven by U*sin(chi), U*sin(chi-2*pi/3), U*sin(chi+2*pi/3), respectively. Reversing the sequence to ACB reverses its handedness.
- S: a standing control obtained by retaining only the sine quadrature of the R field. Its electrode weights are (1,-1/2,-1/2), repeated four times, multiplying U*sin(chi). It is not the alternating twelve-pole arrangement. U denotes the largest absolute electrode amplitude.
- D: the alternating antiphase assignment U_j=(-1)^j*U*sin(chi), producing the dodecapole-leading field in this geometry.

Do not confuse historical field labels A/B/C (R/S/D) with the three effective-dynamics approximations B/F/I introduced below. Do not call S the dodecapole. A twelve-electrode geometry need not have a dodecapolar leading spatial field: the boundary voltage pattern matters. R and S have leading harmonic order n=4; D has n=6. The corresponding leading radial pseudopotentials scale as r^6 and r^10.

The reference particle has mass 100000 u and charge +e. The reference carrier frequency and peak amplitude are 100 kHz and 250 V. The model excludes collisions, friction, gravity, space charge, axial fields and hardware imperfections. A single-particle transverse computation is not a complete experimental trap design or a mass-filter demonstration.

## Full RF equation and leading averaged potential

Write Phi(r,t)=U(t)[phi_c(r) cos chi(t)+phi_s(r) sin chi(t)], E_c,s=-grad(phi_c,s), and

    m r_ddot = q U(t) [E_c(r) cos chi(t) + E_s(r) sin chi(t)],
    chi(t) = chi_0 + integral_0^t Omega(s) ds,  Omega=2*pi*f.

Integrate in physical time, or in a time normalized to one fixed reference frequency. A changing f is implemented through the integrated phase, not by resetting the phase or dividing the physical acceleration by the current frequency squared. Preserve the absolute RF clock at restarts.

For fixed instantaneous parameters, the leading frozen pseudopotential energy is

    Psi = q^2 U^2 (|E_c|^2+|E_s|^2)/(4 m Omega^2).

Distinguish this approximation from the exact time-dependent RF dynamics. A common amplitude envelope scales Psi by U^2 without independently changing its normalized spatial shape. A compensated chirp U/f=constant preserves this entire leading frozen scalar potential for a fixed field, but changes micromotion and higher-order dynamics. Independent control of normalized spatial shape by individual electrode signals has not been demonstrated.

For nearly radial motion in Psi proportional to r^(2n-2), conservation of the adiabatic action predicts turning amplitude a proportional to (Omega/U)^(1/n) and full signed slow period T proportional to (Omega/U)^(2/n). These are leading radial laws, not conservation of energy during a sweep. The micromotion displacement at a fixed slow position scales as U/Omega^2. Therefore a compensated change from 100 to 80 kHz predicts a factor 1.25 for micromotion while preserving the leading radial envelope.

U proportional to f^2 instead preserves the dimensionless coupling only for appropriately rescaled stationary comparisons; it does not make arbitrary finite-speed chirps dynamically identical. Changing time to RF phase introduces an additional parameter-derivative term.

## Main claims supported by the supplied results

1. **Normalization and spatial spectrum determine the ensemble comparison.** At equal 250 V peaks, finite-time R and D retention are statistically unresolved from one another in the original ensemble. At explicitly matched field strength at 4 mm, R retains a larger fraction in the fixed launch domain. At matching radius 6 mm the R-D confidence interval contains zero. This is a conditional comparison, not universal superiority of R.
2. **Higher harmonics matter beyond the rotating leading mode.** Full-field versus leading-mode ablations change R and especially S retention. The large full-field R/S gap is not attributable solely to rotation of two otherwise identical leading pseudopotentials. Removal of all higher modes isolates their combined effect, not a unique causal identification of harmonic n=8.
3. **Compensated sweeps control fine dynamics at nearly unchanged radial extent.** The effect transfers to fixed additional radii and RF phases, reverses angular-response sign on ABC/ACB reversal, and has selected direct P4 force controls. It does not establish improved ensemble capture under a chirp.
4. **Parameter derivatives improve a paired effective angular response, with an explicit accuracy limit.** A truncated effective model describes changes relative to its own stationary control much better than absolute precession slopes. The failed primary absolute-accuracy criterion is part of the result.
5. **Finite AM pulses coherently change radial energy and turning radius.** Their response depends on modulation frequency, depth, phase and pulse duration. A fixed-period radial model reproduces the main map, while a changed-radius test and a duration-induced sign reversal delimit transfer. This is not dissipative cooling or an ensemble acceptance gain.

These are candidates for the contribution of this particular geometry and protocol. The final novelty statement must follow a checked literature comparison. Do not claim the first RF multipole trap, first rotating RF field, first nonlinear precession, first parametric resonance, or first effective magnetic force.

## Angular model and limits

Let b=qU/m, J_c,s=D E_c,s, and V be slow velocity. The candidate truncated model I is

    R_ddot = -grad(psi) - (b^2/Omega^3)[J_c,J_s] V - partial_t a,
    psi = Psi/m,
    a = b^2 (J_c E_s-J_s E_c)/(2 Omega^3),
    [J_c,J_s] = J_c J_s-J_s J_c.

The time derivative is evaluated at fixed slow position. Approximation B keeps only psi; F additionally substitutes current parameters into the velocity term; I also retains -partial_t a. At U/f=constant, a is proportional to 1/f. This is not a complete next-order averaged theory: effective-mass corrections, higher orders and a complete corrected slow-state map are omitted. A local slope of the unoriented oscillation line is not automatically a stationary precession frequency. The general velocity-dependent averaging mechanism is known from prior work.

For a pure rotating octupole in the convention used in the calculations, a=-gamma J R/6 and P_theta=L_z-gamma*r^2/6 is a canonical invariant of model I, with J(x,y)=(-y,x). This tests the internal truncated model; it is not an exact invariant of the anisotropic full N48 field or of the RF trajectory. A residual angle after a closed parameter cycle is reported as finite-protocol phase memory, not as a proven geometric phase independent of timing.

## Suggested manuscript organization

1. Introduction with an integrated, verified related-work discussion.
2. Electrode geometry, voltage assignments, full RF dynamics and numerical methods.
3. Field spectra, averaged potentials and comparison normalizations.
4. Finite-time transverse acceptance, ablations and sensitivity.
5. Ordinary and compensated frequency/amplitude sweeps.
6. Handed angular response, parameter derivatives, closed cycles and theory limits.
7. Finite AM pulses, radial model and transfer limits.
8. Discussion and conclusions; keep local orbit-control results separate from ensemble confinement.

Use appendices or supplementary material for filtering, initial-state matching, detailed sensitivity budgets and additional plots. This is a scientific narrative, not a chronological report of software stages. Do not put internal version names, checkpoint IDs or machine paths in the article's main exposition.

## Literature starting points and search task

Verified bibliographic starting points are supplied in verified_references.bib. Paul (1990), DOI 10.1103/RevModPhys.62.531, supplies RF-trapping background. Rahav, Gilary and Fishman (2003), DOI 10.1103/PhysRevA.68.013820, provides a high-frequency effective-Hamiltonian foundation. Kirillov and Levi (2017), DOI 10.1088/1361-6544/aa59a0, concerns an inertial-frame effective Coriolis force. Cox and Levi, arXiv:1707.04970, explicitly addresses a general ponderomotive magnetic-like force. Their existence prevents a novelty claim for the general velocity-dependent force. Metadata and limited abstract-level context have been checked; the necessary full-text theoretical comparisons remain to be completed.

Extend the search to multipole/dodecapole ion traps, rotating RF multipoles, nonlinear RF precession, amplitude/parametric excitation, chirped drives, and averaging with slowly changing parameters. Verify each paper and the precise claim it supports. A short seed bibliography is not a systematic novelty audit. Never invent references, numerical comparisons, experimental validation or missing results.

## Input authority and figure use

experimental_log.md fixes the numerical results and their definitions; supporting_data contains copied source tables, and claim_ledger.json links key numbers to exact rows. figures/info.json lists eight main-article candidate figures in the format consumed by PaperOrchestra (name, caption). Figures with S prefixes and figures/supporting_info.json are optional supporting material, not additional evidence for untested conclusions. Keep the existing plots; run without the plotting agent. Preserve negative results and distinguish nominal practical thresholds, statistical intervals, filter sensitivity and mesh sensitivity.

Author names, affiliations, funding, final journal choice, data-deposit identifiers and the exact AI-use disclosure require author-supplied information or final verification. Do not fill them with invented values. The selected PRE Regular Article layout is a working target, not a claim of submission, acceptance or journal endorsement.
