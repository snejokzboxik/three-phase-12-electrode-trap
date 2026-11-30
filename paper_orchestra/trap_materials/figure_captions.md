# Figure captions and roles

## 01_geometry.png (main)

Voltage assignments in the same twelve-electrode transverse geometry. Electrode centers are at radius 10 mm and electrode radii are 1.5 mm. The dashed circle is the absorbing diagnostic aperture at 8 mm, not an electrode. The grounded computational outer boundary at 25 mm is outside the displayed window. (a) R groups carry sin(chi), sin(chi-2pi/3), sin(chi+2pi/3). (b) S weights (1,-1/2,-1/2) multiply sin(chi); this is the standing-quadrature control. (c) D alternates +sin(chi) and -sin(chi). Labels show voltage assignment, not instantaneous voltage. The leading harmonic orders are 4 for R/S and 6 for D.

## 02_acceptance_harmonics.png (main)

Finite-time transverse retention at 1000 RF periods (10 ms), 100 kHz, mass 100000 u, charge +e, initial RF phase zero, positions uniform in a disk of radius 7.5 mm and velocities uniform in a disk with maximum transverse kinetic energy 5 eV. (a) Equal 250 V peaks: four independent Sobol scrambles, 1024 common states per model; field matching at 4 mm: eight scrambles, 2048 states per model. Matched peaks are R 250 V, S 353.5534 V, D 755.6575 V. S matches the leading R intensity; D matches the full angular-mean R intensity locally. (b) Full N48 versus leading-only fields uses the identical first four scrambles, 1024 states per model. Bars are 95% replica Student-t intervals, not FEM error bounds. Full and leading D use their respective full/leading normalization targets. A local match does not equate spatial profiles.

## 03_normalization_phase.png (main)

Sensitivity of 1000-RF retention on a fixed subset of four Sobol scrambles with 64 shared states per scramble (256 per scheme and condition). (a) Matching radii 2,4,6 mm at initial RF phase zero vary only the D peak; R/S stay at 250/353.5534 V. At 6 mm the paired R-D interval includes zero. (b) At a 4 mm matching radius, phases 0,90,180,270 degrees are checked separately. These four phases are not a uniform phase average. Bars are 95% replica Student-t intervals for retention, not deterministic numerical-error bounds; paired intervals are tabulated separately.

## 04_chirp_robustness.png (main)

Held-out compensated-chirp controls at slow radii 4.5 and 5 mm, RF phases zero and 90 degrees, slow azimuth +22.5 degrees, zero slow velocity with leading micromotion matching, and ABC, ACB or alternating D drives. Compare a constant 100 kHz/250 V drive with a smooth change to 80 kHz/200 V at U/f constant. The panel comprises 17 constant/chirped pairs, including selected direct P4 and h35/h50 controls; all are retained to their specified horizons. Turning-radius changes are below the practical 0.1% criterion, with a maximum observed change 0.00224255%; micromotion increases by approximately 25%. The angular-response sign reverses in all four ABC/ACB radius/phase conditions. Uncertainty marks describe extraction/window or deterministic control sensitivity as indicated, not statistical ensemble confidence intervals. This is an orbit-transfer test, not a chirped ensemble-capture result.

## 05_paired_angular_response.png (main)

Secondary paired angular-response diagnostic for compensated carrier sweeps, showing the leading n=4 field (left) and full N48 R field (right). F includes the current velocity correction and I additionally the fixed-position parameter derivative -partial_t a; RF denotes full RF dynamics. Each predicted change subtracts that model's own stationary control at the same orbit age. Upper panels show changes and lower panels absolute errors; dotted curves are secondary diagnostic thresholds based on deterministic sensitivity budgets, not statistical confidence intervals. Pointwise I errors on nonclosed changes are at most 0.303% for n=4 and 1.439% for N48. This diagnostic was introduced after a stationary bias was identified. The primary absolute-slope criterion passes only 4/17 transitions and must not be replaced by the better secondary result. Additional n=4+n=8 results are tabulated separately, not shown here.

## 06_canonical_memory.png (main)

Mechanical (upper) and canonical (lower) angular momenta per unit mass for a pure rotating octupole under a compensated down-ramp lasting five initial slow periods. The shaded interval marks the frequency/amplitude ramp, not a closed down/up cycle. In the convention used here, P_theta=L_z-gamma*r^2/6 is the invariant of truncated model I. F omits the parameter-derivative force and develops a canonical drift. The RF diagnostic shows residual fast/extraction oscillations and approximate, not exact, agreement. This invariant is not imposed on anisotropic N48. Separate closed-cycle angle-memory results are in the supplied tables and text; they are not plotted in this figure.

## 07_am_response_map.png (main)

Discrete finite-pulse AM response at carrier 100 kHz, baseline 250 V, matched slow radius 4 mm, azimuth +22.5 degrees, zero slow velocity and RF phase zero. For each R/D orbit, alpha=f_AM*T takes 1,1.5,1.8,2,2.2,2.5,3,4 and modulation depth d takes 0.01,0.05,0.15; modulation phase is -pi/2. The envelope has 1T initial hold, 0.5T rise, 4T plateau, 0.5T fall and 2T final hold. Color represents 100*delta, delta=(G_AM-G_power)/G_const with G the final/initial averaged diagnostic energy ratio. The power control matches phase-mean U^2 at fixed time. There are 48 AM points plus eight controls; 20/48 meet the practical effect threshold and sensitivity criterion. Cells are evaluated points, not an interpolated resonance boundary. R/D horizons use equal slow-period counts, not equal physical times.

## 08_am_transfer.png (main)

AM phase and transfer checks at depth 0.05 and the alpha=2.2 setting selected by the predeclared rule after the main map. Upper panels show phase dependence; lower panels show nominal and changed conditions. RF is represented by circles or bars, and crosses denote the radial model. Upper error bars add observed filter-window sensitivity and the selected numerical budget; they are not statistical confidence intervals or universal continuum-error bounds. The energy diagnostic is defined as in the AM map; it is not temperature. Five of six transfer conditions pass the original sign/10% criterion. Doubling R's plateau from 4T to 8T changes the excess from +88.686% to -17.485%, while D remains positive at +23.664%. All 84 main/control/validation RF trajectories remain within the aperture on their own horizons. This is coherent single-orbit energy control, not cooling or an increase of ensemble acceptance.

## S01_potential_profiles.png (supporting)

Leading frozen pseudopotential profiles of full N48 R/S/D at the 4 mm matching normalization. Lines show angular means and shading the angular ranges, normalized to the mean R potential at 4 mm. Leading R/S and D radial powers are 6 and 10. The scalar averaged profiles do not by themselves predict the full-RF finite-time acceptance or establish a barrier-based loss mechanism.

## S02_radial_chirp_laws.png (supporting)

Turning radii for constant, amplitude-only, ordinary and compensated chirps on matched slow starts at 4 mm. Reference f/U are 100 kHz/250 V; final values are 100 kHz/200 V, 80 kHz/250 V, and 80 kHz/200 V for the three changes. Ramp durations are T* or 5T*, T*=4.212237512382 ms, with a 1T* initial hold and 2T* final hold. R and D share physical times but not the same number of their own slow periods. Leading action-conservation predictions are approximate, and finite-speed agreement is not uniformly monotonic.

## S03_absolute_angular_limits.png (supporting)

Absolute angular slopes and coordinate discrepancies of the B/F/I effective approximations against full RF dynamics. The primary final absolute-slope criterion is met by I in only 4/17 transitions; steady-drive bias persists even in the pure order-4 field. This failed stronger test is retained alongside the successful secondary paired diagnostic. Deterministic extraction and mesh/step sensitivities are not statistical confidence intervals or continuum bounds.

## S04_radial_AM_model.png (supporting)

Full RF finite-pulse AM responses and an r^6/r^10 radial model calibrated only to previously measured constant-drive periods. The main-map energy-excess RMS errors against h50 RF are 0.679543 percentage points for R and 0.023191 for D; the D residual is below selected observed mesh sensitivity. The model describes the longer-pulse sign reversal but overpredicts the R 4.5 mm response (about 89.920% versus RF 73.016%). Joining lines guide the eye between evaluated frequencies and do not resolve an unmeasured band.

## S05_finite_survival.png (supporting)

Full-RF finite-time survival curves. (a) Primary matched ensemble: 2048 instantaneous physical starts per model, phase zero, matching radius 4 mm, horizon 1000 RF. (b) Fixed outcome-blind subset: 128 starts per model, followed to 3000 RF, with earlier exits absorbing. Between 1000 and 3000 RF, retained counts change R 112 to 112, S 29 to 28, D 75 to 72. These selected finite horizons do not demonstrate infinite stability; the smaller subset must not replace the primary ensemble denominator.
