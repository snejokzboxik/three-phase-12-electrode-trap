# Numerical results for the twelve-electrode RF-trap manuscript

Prepared 2026-11-29 from completed calculations recorded on 2026-11-24 and 2026-11-25. This is a simulation and theory record, not a laboratory experimental report. Numbers and negative results below constrain the manuscript. Additional machine-readable source tables are in supporting_data; claim_ledger.json records exact source cells for selected headline results. The underlying repository state includes uncommitted work beyond base commit e5e6b24, so a base commit alone does not identify the complete dataset.

## 1. Common geometry and force model

Twelve identical electrodes: centers on a 10 mm radius circle, electrode radius 1.5 mm, grounded outer computational boundary radius 25 mm. Absorbing diagnostic aperture: 8 mm. Use the voltage assignments R/S/D in idea_sparse.md. Fields are solutions of the same two-dimensional Laplace boundary problem; R/S have leading spatial order 4, D order 6. A finite outer grounded boundary is part of the numerical model.

Reference parameters: m=100000 u=1.6605390666e-22 kg, q=+e, carrier f=100000 Hz, peak U=250 V unless the normalization table says otherwise. No friction, collisions, gravity, collective forces or axial confinement. The computed fraction is transverse finite-time retention in a specified launch domain, not the probability for all possible experimental injections.

Fields: native elementwise P4 gradients on nominal h50 and h35 meshes, and smooth harmonic reconstructions through order N48 fitted from those fields. N48 is a spatial harmonic cutoff, not 48 electrodes or a temporal integration order. Most trajectories use N48. Direct P4 trajectories are explicitly identified below. The full RF equation, not the pseudopotential equation, determines RF-trajectory retention.

DOP853 is used with reference-time scaling. Typical N48 tolerances are rtol=2e-10 and scalar atol=2e-12 in fixed dimensionless units, maximum step 1/64 of the relevant fastest drive cycle, with selected 1/128 controls. Preserve global phase on restart. The ensemble's compiled C++ DOP853 backend is separately validated against SciPy; it retains all N48 terms, uses double precision and no fast-math. First exits are absorbing. An unresolved solver/event audit is not an escaped or retained observation.

## 2. Two distinct initial-state protocols

**Ensemble protocol:** positions uniform in area in a disk r0<=7.5 mm and velocities uniform in area in a velocity disk with E_perp<=5 eV. The same instantaneous physical state is launched in each compared field. Primary phase chi0=0 and horizon 1000 RF=10 ms. This is not slow-state matching.

**Orbit-control protocol:** nominal slow position r=4 mm at azimuth +22.5 degrees, zero slow velocity, and leading micromotion added to create the full initial state. Later held-out controls use 4.5 and 5 mm and RF phases 0 and 90 degrees. This leading map is not an exact all-order slow-coordinate transformation. Measure the turning radius from slow maxima, not the instantaneous endpoint. Use RF-phase-aware windows during a chirp; compare windows and an inverse leading micromotion map on stationary tails. A slope of the oscillation-line angle on a finite tail is a local angular diagnostic; this qualification is particularly important for D.

## 3. Finite-time ensemble comparison

### 3.1 Original equal-peak reference

All peaks U=250 V; four independent scrambled Sobol replicates, 256 common states per replicate, 1024 states per scheme; phase 0 and 1000 RF horizon.

| Scheme | Retained / launches | Retention | A4 (m^4/s^2) |
|---|---:|---:|---:|
| R | 888/1024 | 86.71875% | 4.645116 |
| S | 132/1024 | 12.890625% | 0.690490 |
| D | 897/1024 | 87.597656% | 4.692195 |

Paired R-D=-0.878906 percentage points, approximate replica Student-t 95% interval [-4.52,+2.76] percentage points. R and D are not resolved from one another by this reference. Equal peaks do not equalize RF field intensity or pseudopotential depth.

### 3.2 Matched primary ensemble

Eight independent scrambles, 256 common states each, 2048 states per scheme. Scramble seed 121112+104729*replicate. First four scrambles reproduce the original reference starts. Same launch domain, mass, frequency, phase and horizon as above. Voltage normalization:

- R=250 V.
- S=250*sqrt(2)=353.5533906 V, matching the leading order-4 quadrature intensity of R.
- D=755.6575063 V, matching the angular mean of |E_c|^2+|E_s|^2 of full R at r*=4 mm.

S/R retain different higher harmonics; this is not complete full-field matching. D/R have different radial powers and spatial profiles even where the angular mean is locally matched.

| Scheme | Retained / launches | Retention (%) | 95% retention interval (%) | A4 (m^4/s^2) |
|---|---:|---:|---:|---:|
| R | 1775/2048 | 86.669922 | [85.455040,87.884804] | 4.642501 |
| S | 467/2048 | 22.802734 | [21.658904,23.946565] | 1.221435 |
| D | 1239/2048 | 60.498047 | [59.671190,61.324904] | 3.240596 |

| Paired contrast | Difference (percentage points) | 95% interval (percentage points) |
|---|---:|---:|
| R-S | 63.867188 | [62.449060,65.285315] |
| R-D | 26.171875 | [24.620357,27.723393] |

The predeclared half-width target <=5 percentage points is met. Intervals use replicate-level means and Student-t across the independent scrambles, preserving pairing within each scramble. They are not binomial intervals from treating all Sobol points as independent random samples; they do not include FEM systematic error or simultaneous coverage for every comparison. A4 is the retained fraction times the chosen four-dimensional physical launch-domain measure, not all available trapping phase space.

For a strict normalization comparison on the identical first four scrambles (1024 states), matched counts are R=888, S=239, D=615, versus equal-peak counts 888,132,897. Increasing D's voltage in this protocol does not increase its finite-time acceptance monotonically. This observation alone does not identify the mechanism of every loss.

### 3.3 Matching radius, RF phase and higher harmonics

Radius sensitivity uses the same 256 states (four scrambles of 64), phase 0; R/S remain unchanged while D voltage changes.

| Matching radius (mm) | D peak (V) | R retention (%) | D retention (%) | R-D 95% interval (percentage points) |
|---|---:|---:|---:|---:|
| 2 | 3020.0801 | 87.109375 | 28.906250 | [51.99,64.42] |
| 4 | 755.6575 | 87.109375 | 59.765625 | [19.10,35.59] |
| 6 | 342.7784 | 87.109375 | 85.546875 | [-2.50,5.62] |

At 6 mm the R-D interval includes zero. These points are different drive normalizations, not a voltage optimization or universal ranking.

RF-phase sensitivity at r*=4 mm, on the same 256 states:

| Initial RF phase | R retention (%) | S retention (%) | D retention (%) |
|---|---:|---:|---:|
| 0 degrees | 87.109375 | 20.703125 | 59.765625 |
| 90 degrees | 86.328125 | 27.734375 | 70.703125 |
| 180 degrees | 85.546875 | 23.046875 | 61.328125 |
| 270 degrees | 85.937500 | 24.218750 | 70.312500 |

This is a four-phase check, not a uniform phase average. Ordering R>D>S persists in these four panels; D changes by approximately 10.94 percentage points between phases 0 and 90.

Leading-mode ablations on the first four scrambles, 1024 states per scheme:

| Scheme | Full N48 retention (%) | Leading-mode retention (%) | Full minus leading 95% interval (percentage points) |
|---|---:|---:|---:|
| R | 86.718750 | 79.785156 | [4.76,9.11] |
| S | 23.339844 | 71.386719 | [-51.98,-44.12] |
| D | 60.058594 | 60.839844 | [-1.66,0.10] |

Leading controls retain only n=4 for R/S and n=6 for D. Ideal D matches leading R; full D matches full R, so the D ablation also includes that small normalization distinction. The ideal R-S contrast is 8.398438 percentage points [5.99,10.81], compared with 63.378906 percentage points for full R/S on the same states. All-higher-mode removal identifies a combined spectral effect; it does not independently isolate n=8.

### 3.4 Numerical and temporal checks

Step reduction 1/64 to 1/128 RF changes no classifications in the 128 checked states per scheme. Mesh h35 relative to h50 changes none for R/S and two for D (net +1.5625 percentage points in that subset). This finite subset does not bound continuum error.

A fixed outcome-blind selection of 16 states per scramble, 128 per scheme, is continued from 1000 to 3000 RF (10 to 30 ms). Counts on the identical subset: R 112->112, S 29->28, D 75->72. Prior exits remain absorbing. Zero additional R exits does not imply zero probability of late loss. No 100000 RF series was completed.

Twelve independent current SciPy checks agree in classification with compiled N48; maximum final dimensionless state difference is about 1.35e-11. Twelve direct P4 controls (two fixed initial states, three fields, h35/h50) also agree in classification through 1000 RF; maximum exit-time difference is 3.14e-5 RF and final dimensionless state difference about 7.97e-6. These selected trajectories do not estimate the entire ensemble's reconstruction error.

The first direct-control batch had a wrong C-sector tiling because of a legacy default-argument loader bug. It is explicitly rejected, and only the corrected batch contributes. The primary N48 ensemble did not use that loader. The full task comprises 14208 panel records, including reused or absorbing outcomes, not 14208 independent observations. Exactly 1028 archival outcomes were reused, 1024 physically identical radius-panel outcomes reused, 168 prior absorbing exits carried forward, and 11988 records newly integrated. There are no unresolved outcomes. Twenty-three associated tests passed. Do not turn computational record counts into an enlarged statistical denominator.

## 4. Amplitude and carrier-frequency sweeps

The RF phase is integrated continuously. A finite smooth ramp uses h(s)=3s^2-2s^3, clipped outside [0,1], with zero endpoint derivative. Four protocols: constant, amplitude-only 250->200 V at 100 kHz, ordinary chirp 100->80 kHz at 250 V, compensated chirp 100->80 kHz with 250->200 V. Their final leading frozen-potential scale factors are 1,0.64,1.5625,1.

The initial implementation pilot used an instantaneous zero-velocity start for only 1 ms; it is not the source of secular-control conclusions. The subsequent matched-slow-state series contains 26 trajectories, all retained: two period calibrations, sixteen main runs and eight numerical-control runs. At 4 mm, measured full signed slow periods are T_R=1.493824862606 ms and T_D=4.212237512382 ms. A common T*=T_D controls timing: initial hold T*, ramp T* or 5T*, final hold 2T*. The slow 5T* case has total horizon 33.697900 ms. Equal physical ramp durations correspond to different numbers of R and D slow periods.

Selected h50 slow-ramp turning radii: constant approximately 4 mm; amplitude-only R=4.228884 mm, D=4.151609 mm; ordinary chirp R=3.783348 mm, D=3.853947 mm; compensated R=4.000051 mm, D=4.000010 mm. Use exact copied tables for publication rounding. Leading adiabatic laws a proportional to (f/U)^(1/n) and T proportional to (f/U)^(2/n) are approximate: better agreement is not monotonic for R over the two measured ramp speeds.

For the compensated slow ramp, micromotion RMS ratios to the constant controls are approximately 1.249935 (R) and 1.250017 (D), consistent with the leading factor 1.25. The measured R local angular slope changes from 45.96823 to 49.81419 rad/s, a difference +3.84596 rad/s. Do not reinterpret this as proof that the full orbital precession scales as 1/f. The gyro coefficient at fixed radius and the slope of the whole orbit are different quantities. D's local slopes drift across observation windows and are not established stationary precession frequencies.

## 5. Held-out control and handedness

The fixed transfer panel uses radii 4.5/5 mm, phases 0/90 degrees, R with both ABC and ACB, and D. It includes 28 N48 and six direct P4 trajectories, giving 17 constant/compensated pairs, all retained on their own fixed horizons. Four short probes are excluded. Scheduling uses previously transferred period estimates; actual measured numbers of slow cycles are in the source table.

All 17 pairs meet the predeclared practical turning-radius change <=0.1%; the largest observed absolute change is 0.00224255%. Micromotion RMS ratios span 1.2493536 to 1.2501721. The practical 0.1% criterion is not a numerical error bar. The angular-response sign reverses on ABC/ACB reversal in all four radius/phase conditions. Magnitudes need not be identical at the same fixed azimuth: odd responses are approximately 6.18 rad/s at 4.5 mm and 9.34-9.38 rad/s at 5 mm, with a nonzero even component reported separately.

Selected direct P4 control uses R at 5 mm/90 degrees on h35 and h50, and D there on h50. Three force and three mesh comparisons pass their predeclared angular-response agreement criterion (max of 5% reference effect and twice measured window sensitivity). This is a tolerance, not a confidence interval. Native auditing checks 575732 steps and 90197 element crossings without position or velocity nudges. Forty-nine associated tests passed. Direct controls concern selected central retained states, not the aperture boundary or the entire control ensemble.

## 6. Effective angular response and closed cycles

Twenty-seven RF trajectories: 23 main and four numerical controls, all retained. Matched nominal radius 4 mm, azimuth 22.5 degrees, phase 0; pure n=4, n=4+n=8 and full N48 R fields; compensated down/up ramps of 1,5,15 initial R periods and closed down/up cycles. Effective coefficients are derived from the field without fitting RF endpoints. A common slow start is extracted before the ramp; alternative matching/filter windows are checked.

Approximations B/F/I are defined in idea_sparse.md. Model I passes the primary absolute final-angular-slope criterion in only 4/17 transitions. Thirteen failures and the unmet conservative down/up discrimination requirement remain in the manuscript. At stationary 100 and 80 kHz even pure n=4 has an absolute truncated-model slope bias. The included terms are not the full next order of averaging.

An explicitly secondary diagnostic was introduced after identifying this stationary bias: subtract each model's own constant-drive prediction at the same orbit age. Pointwise relative errors of I in nonclosed paired angular changes are <=0.303% for n=4, <=1.439% for N48 and <=1.420% for n=4+n=8. The secondary criterion passes 17/17, including cycles, but nearly zero cycle slope changes do not support a precise relative-error statement. Do not promote this post-primary diagnostic to an independently predeclared absolute test.

For the N48 5T down ramp, RF paired change is +3.915795 rad/s, model F +5.778290, model I +3.859439. For the 5T up ramp, RF -3.866503, F -5.769058, I -3.853473 rad/s. After the N48 5T closed cycle, the additional oscillation-line angle relative to the appropriate constant control is 2.240036 degrees; F predicts 3.324803 and I 2.219519 degrees. The final carrier parameters return, but a finite accumulated line rotation remains. This is a protocol-dependent phase-memory result; no timing-independent geometric phase is established.

In pure n=4, the canonical invariant of I is P_theta=L_z-gamma*r^2/6. Its numerical conservation is an internal check of I, not an exact RF invariant. It is not imposed for anisotropic N48. The maximum RF angular-slope change under the selected new step/mesh controls is 0.00371537 rad/s. Fifty-seven associated tests passed. The direct P4 control of the chirped regime belongs to the previous transfer panel; no new direct P4 validation of every effective-model case was performed.

## 7. Finite amplitude-modulation response

Carrier fixed at 100 kHz, base amplitude 250 V, initial matched slow radius 4 mm/azimuth 22.5 degrees, zero slow velocity, RF phase 0. Let

    U_AM(t)=250[1+d*g(t)*cos(2*pi*f_AM*(t-t_on)+phi_AM)] V,
    U_power(t)=250 sqrt(1+d^2*g(t)^2/2) V.

The smooth envelope consists of initial hold 1T, turn-on 0.5T, plateau 4T, turn-off 0.5T, final hold 2T. T is each scheme's previously measured full signed slow period. Thus the main R horizon is about 11.95 ms and D about 33.70 ms: equal cycle counts, not equal physical times. U returns to 250 V after the pulse. The power control matches mean U_AM^2 over modulation phase at fixed time, not an exactly equal time-integrated RF dose for every finite pulse.

Use E*=m|V_slow|^2/2+Psi_250V, evaluated with phase-aware RF filtering. It is a diagnostic in the unmodulated potential, not instantaneous exact RF energy, temperature or an exact invariant. Define G=<E*>_after/<E*>_before and delta=(G_AM-G_power)/G_const. Report 100*delta in percent. The practical effect criterion is |delta|>=0.1 and exceeding twice the observed numerical/window sensitivity, not a statistical significance test.

There are 84 RF trajectories: 56 main-map/control and 28 validation/control, all retained; two probes excluded. Main map: d=0.01,0.05,0.15 and alpha=f_AM*T=1,1.5,1.8,2,2.2,2.5,3,4, with phi_AM=-pi/2. There are 48 AM map points; 20 satisfy the practical effect criterion. The remaining eight map-series runs are constant/power controls. Highest sampled radius over the full series: 5.1633 mm. No exits on these selected starts is not an ensemble retention estimate.

At depth 0.05:

| Scheme | alpha | Energy excess 100*delta (%) | Turning-radius change relative to constant (%) |
|---|---:|---:|---:|
| R | 1.8 | -43.518 | -9.065 |
| R | 2.2 | +88.686 | +11.114 |
| D | 1.8 | -33.010 | -3.928 |
| D | 2.2 | +58.545 | +4.716 |

At alpha=2.2 and depth 0.05, modulation phases (-pi/2,0,+pi/2,pi) give energy excesses R=(88.686,-13.316,100.500,32.922)% and D=(58.545,-10.904,76.807,34.448)%. These four phases are not a complete phase optimization. At this depth the final response is nonlinear; opposite phases need not produce opposite final signs.

The alpha=2.2 validation frequency was selected after the complete map by a predeclared maximum-response/exit rule. Transfer is not an independent blind choice of the nominal frequency, but the additional conditions did not enter that selection. Five of six transfer conditions pass the original sign/10% criterion. Doubling the plateau to 8T changes R from +88.686% to -17.485%, while D becomes +23.664%. At 4.5 mm, R gives +73.016% and D +60.206%; at RF phase 90 degrees, R +89.134% and D +57.899%. Retain the unfavorable duration result.

The radial potentials proportional to r^6 (R) and r^10 (D) are calibrated only to the pre-existing stationary periods, not fitted to AM endpoints. For the main 24 points per scheme, RMS energy-excess errors against h50 RF are 0.679543 percentage points (R) and 0.023191 (D). These are errors against a numerical reference, not continuum or experimental accuracy. At the selected alpha=2.2/depth=0.05 point, mesh sensitivity is 0.328945 percentage points (R) and 1.390099 (D); step sensitivity is much smaller. The small D model residual is below observed mesh sensitivity.

The same radial model predicts R's long-pulse sign reversal (-17.087% versus RF -17.485%), but at 4.5 mm predicts about +89.920% versus RF +73.016%; quantitative radius transfer is limited. Sixty-four associated tests passed. AM runs use N48; a direct native-P4 validation of AM was not performed. Selected numerical controls are not uniform error bars on all map points, especially depth 0.15.

## 8. Interpretation, figure roles and remaining work

The main supported narrative links voltage pattern, higher harmonics and local normalization to finite-time confinement, then demonstrates orbit control beyond a single frozen scalar potential. Coherent single-orbit excitation/de-excitation is not ensemble cooling. A common voltage envelope scales a fixed normalized leading potential; it does not demonstrate independent spatial reshaping. The derivative angular model has a useful paired response but fails the stronger absolute-accuracy test.

Main candidate figures are listed in figures/info.json. Optional supporting figures cover absolute angular-model failures, detailed radial laws/model agreement, potential profiles and survival curves. Error bars mean different things across these plots: use their captions. Figure selection does not supply missing measurements.

Literature synthesis and a final novelty audit remain to be done; the supplied four-reference seed is a starting set. No manuscript-generation API has been run during preparation of this package. Author names/affiliations, funding, actual AI-use disclosure and a truthful data-availability statement remain author-controlled metadata. Do not invent them. Large RF segment arrays are retained locally; copied tables/figures do not constitute a complete raw-data release.
