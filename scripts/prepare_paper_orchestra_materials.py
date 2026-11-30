"""Prepare local, checked PaperOrchestra inputs without running any AI API.

Existing scientific outputs are read only. Copies, provenance, a geometry
schematic, claim ledger and layout proof are written under paper_orchestra.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import shutil
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Patch

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'paper_orchestra'
RAW=PACKAGE/'trap_materials'
TEMPLATE=PACKAGE/'templates/pre'
DATE='2026-11-29'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def table(path):
    with (ROOT/path).open(encoding='utf-8',newline='') as stream:return list(csv.DictReader(stream))

def main():
    figures=RAW/'figures';figures.mkdir(parents=True,exist_ok=True)
    data=RAW/'supporting_data';data.mkdir(exist_ok=True)
    provenance=[];ledger=[]
    def copy(source,destination):
        source=ROOT/source;destination=PACKAGE/destination
        destination.parent.mkdir(parents=True,exist_ok=True)
        expected=sha(source)
        if destination.exists() and sha(destination)!=expected:
            raise ValueError(f'Destination changed; review rather than overwrite: {destination}')
        if not destination.exists():shutil.copyfile(source,destination)
        assert sha(source)==sha(destination)==expected
        provenance.append(dict(source=source.relative_to(ROOT).as_posix(),destination=destination.relative_to(PACKAGE).as_posix(),sha256=expected))
    sources={
        'geometry.json':'outputs/meshes/gmsh_50um/trap.json',
        'period_calibration.json':'outputs/article_control_study/v2/baseline_periods.json',
        'chirp_slow_metrics.csv':'outputs/article_control_study/v2/slow_summary.csv',
        'chirp_contrasts.csv':'outputs/article_control_study/v2/protocol_contrasts.csv',
        'chirp_numerical_controls.csv':'outputs/article_control_study/v2/paired_numerical_controls.csv',
        'held_out_contrasts.csv':'outputs/article_control_study/v3/paired_contrasts.csv',
        'handedness.csv':'outputs/article_control_study/v3/phase_reversal.csv',
        'chirp_force_mesh_controls.csv':'outputs/article_control_study/v3/force_mesh_controls.csv',
        'chirp_native_audit.csv':'outputs/article_control_study/v3/native_audit.csv',
        'angular_model_contrasts.csv':'outputs/article_control_study/v4/angular_response.csv',
        'closed_cycle_memory.csv':'outputs/article_control_study/v4/phase_memory.csv',
        'canonical_momentum.csv':'outputs/article_control_study/v4/canonical_momentum.csv',
        'angular_numerical_controls.csv':'outputs/article_control_study/v4/numerical_controls.csv',
        'am_metrics.csv':'outputs/article_control_study/v5/all_metrics.csv',
        'am_transfer.csv':'outputs/article_control_study/v5/transfer_checks.csv',
        'am_numerical_controls.csv':'outputs/article_control_study/v5/numerical_controls.csv',
        'am_forecast.json':'outputs/article_control_study/v5/radial_forecast.json',
        'matched_acceptance.csv':'outputs/article_control_study/v6/estimates.csv',
        'matched_paired_contrasts.csv':'outputs/article_control_study/v6/paired_contrasts.csv',
        'matched_sensitivity.csv':'outputs/article_control_study/v6/numerical_sensitivity.csv',
        'harmonic_ablations.csv':'outputs/article_control_study/v6/harmonic_ablations.csv',
        'acceptance_native_comparisons.csv':'outputs/article_control_study/v6/native_comparisons.csv',
        'acceptance_analysis.json':'outputs/article_control_study/v6/analysis.json',
        'equal_peak_acceptance.csv':'outputs/octupole_comparison_home/dimensionless_acceptance_v12/results/baseline_equal_250V_phase0_N1000/acceptance_estimates.csv',
        'equal_peak_paired_contrasts.csv':'outputs/octupole_comparison_home/dimensionless_acceptance_v12/results/baseline_equal_250V_phase0_N1000/paired_acceptance_differences.csv',
        'RF_R_quadratures_h50.json':'outputs/abc_validation/direct_fem_validation/v2/h50_P4/diagnostic_N48.json',
        'RF_D_quadratures_h50.json':'outputs/octupole_comparison_home/confinement_maps_v11/fields/h50_P4_C/reconstruction_N48_C.json',
    }
    for name,source in sources.items():copy(source,f'trap_materials/supporting_data/{name}')
    # Verify selected stage-6 scientific sources against its frozen delivery manifest.
    frozen=read(ROOT/'outputs/article_control_study/v6/manifest.json')
    for source in sources.values():
        prefix='outputs/article_control_study/v6/'
        if source.startswith(prefix):assert sha(ROOT/source)==frozen['artifacts_sha256'][source[len(prefix):]]
    def claim(identifier,filename,selector,column,scale=1.,unit='',expected=None,tol=1e-8):
        rows=[(i,row) for i,row in enumerate(table(sources[filename])) if all(row[k]==str(v) for k,v in selector.items())]
        if len(rows)!=1:raise ValueError((identifier,'nonunique source selector',len(rows)))
        index,row=rows[0];raw=float(row[column]);value=raw*scale
        if expected is not None:assert abs(value-expected)<=tol,(identifier,value,expected)
        ledger.append(dict(claim_id=identifier,packaged_source='supporting_data/'+filename,selector=selector,csv_data_row_zero_based=index,
                           column=column,raw_value=raw,scale=scale,value=value,unit=unit,source_sha256=sha(ROOT/sources[filename])))
        return value
    for k,count,mean in [('A',1775,.86669921875),('B',467,.22802734375),('C',1239,.60498046875)]:
        s={'panel':'primary','kind':k}
        claim(f'primary_{k}_retained','matched_acceptance.csv',s,'retained',expected=count,tol=0)
        claim(f'primary_{k}_fraction','matched_acceptance.csv',s,'mean',expected=mean,tol=1e-14)
        claim(f'primary_{k}_denominator','matched_acceptance.csv',s,'n',expected=2048,tol=0)
    for right,expected in [('B',63.8671875),('C',26.171875)]:
        claim(f'primary_R_minus_{right}_pp','matched_paired_contrasts.csv',{'panel':'primary','left':'A','right':right},'mean',100,'percentage points',expected)
    for k,retained in [('A',888),('B',132),('C',897)]:
        # Exact original estimate counts are derived from the stored fraction.
        claim(f'equal_{k}_retained','equal_peak_acceptance.csv',{'model':f'{k}_h50_scale1'},'retention_fraction_mean',1024,'states',retained)
    for scheme in ('R','D'):
        for protocol in ('constant','amplitude_down','chirp_down','compensated_down'):
            claim(f'{scheme}_{protocol}_radius_mm','chirp_slow_metrics.csv',
                  {'stage':'main','scheme':scheme,'ramp_common_periods':'5.0','protocol':protocol,'mesh_um':'50','steps':'64'},
                  'mean_turning_radius_m',1000,'mm')
    for scheme in ('R','D'):
        claim(f'{scheme}_compensated_micro_ratio','chirp_contrasts.csv',{'scheme':scheme,'ramp_common_periods':'5.0','protocol':'compensated_down'},'micromotion_turning_ratio')
    for scheme,alpha,expected in [('R',1.8,-43.518),('R',2.2,88.686),('D',1.8,-33.010),('D',2.2,58.545)]:
        selector={'scheme':scheme,'kind':'am','role':'map','depth':'0.05','frequency_ratio':str(alpha)}
        claim(f'AM_{scheme}_{alpha}_energy_pct','am_metrics.csv',selector,'energy_excess_vs_power',100,'percent',expected,.001)
        claim(f'AM_{scheme}_{alpha}_radius_change_pct','am_metrics.csv',selector,'radius_ratio_vs_constant',100,'percent ratio')
    for scheme,expected in [('R',-17.485),('D',23.664)]:
        claim(f'AM_{scheme}_long_pulse_pct','am_transfer.csv',{'scheme':scheme,'condition':'duration'},'energy_excess',100,'percent',expected,.001)
    for model,expected in [('RF',2.240036),('I',2.219519),('F',3.324803)]:
        claim(f'N48_cycle5_{model}_degrees','closed_cycle_memory.csv',{'variant':'N48','ramp_periods':'5.0','model':model},'paired_offset_deg',1,'degrees',expected,.000002)
    angular=table(sources['angular_model_contrasts.csv'])
    tests=[r for r in angular if r['model']=='I']
    assert len(tests)==17 and sum(r['angle_agreement_pass']=='True' for r in tests)==4
    assert sum(r['secondary_response_pass']=='True' for r in tests)==17
    held=table(sources['held_out_contrasts.csv']);assert len(held)==17 and all(r['radius_practical_pass']=='True' for r in held)
    main_am=[r for r in table(sources['am_metrics.csv']) if r['role']=='map' and r['kind']=='am']
    assert len(main_am)==48 and sum(r['significant_energy_response']=='True' for r in main_am)==20
    assert len(table(sources['am_metrics.csv']))==84
    transfer=table(sources['am_transfer.csv']);assert len(transfer)==6 and sum(r['transfer_pass']=='True' for r in transfer)==5
    analysis=read(ROOT/sources['acceptance_analysis.json']);assert analysis['complete_records']==14208
    assert analysis['native_controls']['classification_agrees']==12 and analysis['scipy_controls']['passed']
    write(RAW/'claim_ledger.json',dict(prepared=DATE,cells=ledger,derived_checks=dict(held_out_pairs=17,angular_primary_pass=4,angular_primary_n=17,
        angular_secondary_pass=17,AM_map_points=48,AM_resolved=20,AM_all_trajectories=84,AM_transfer_pass=5,AM_transfer_n=6,
        acceptance_panel_records=14208,acceptance_native_classification_agreement=12)))
    # A scientific schematic of the saved geometry, not a generated research result.
    geometry=read(ROOT/sources['geometry.json'])['geometry'];assert geometry['electrode_count']==12
    assert geometry['electrode_orbit_radius']==.010 and geometry['electrode_radius']==.0015 and geometry['outer_domain_radius']==.025
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none','savefig.dpi':220})
    fig,axes=plt.subplots(1,3,figsize=(10.8,3.8),layout='constrained')
    colors=['#176B91','#B05D1E','#7151A9'];theta=np.arange(12)*2*np.pi/12
    for ax,kind,title in zip(axes,['R','S','D'],['(a) R: ABCABC','(b) S: standing control','(c) D: alternating antiphase']):
        for j,t in enumerate(theta):
            if kind=='R':color=colors[j%3];label='ABC'[j%3]
            elif kind=='S':color=colors[0] if j%3==0 else colors[1];label='1' if j%3==0 else '-1/2'
            else:color=colors[0] if j%2==0 else colors[1];label='+' if j%2==0 else '-'
            ax.add_patch(Circle((10*np.cos(t),10*np.sin(t)),1.5,facecolor=color,edgecolor='#25313B',lw=.6))
            ax.text(10*np.cos(t),10*np.sin(t),label,color='white',ha='center',va='center',fontsize=8 if kind=='S' else 10)
        ax.add_patch(Circle((0,0),8,fill=False,color='#5A626B',ls='--',lw=1))
        ax.plot(0,0,'+',color='#25313B',ms=6);ax.text(0,-3,'8 mm aperture',ha='center',fontsize=9)
        ax.set(xlim=(-12,12),ylim=(-12,12),aspect='equal',xlabel='x (mm)',title=title)
        ax.set_xticks([-10,0,10]);ax.set_yticks([-10,0,10]);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('y (mm)')
    for ext in ('png','pdf','svg'):fig.savefig(figures/f'01_geometry.{ext}',bbox_inches='tight')
    plt.close(fig)
    registry=[
      ('01_geometry',None,'main',
       'Voltage assignments in the same twelve-electrode transverse geometry. Electrode centers are at radius 10 mm and electrode radii are 1.5 mm. The dashed circle is the absorbing diagnostic aperture at 8 mm, not an electrode. The grounded computational outer boundary at 25 mm is outside the displayed window. (a) R groups carry sin(chi), sin(chi-2pi/3), sin(chi+2pi/3). (b) S weights (1,-1/2,-1/2) multiply sin(chi); this is the standing-quadrature control. (c) D alternates +sin(chi) and -sin(chi). Labels show voltage assignment, not instantaneous voltage. The leading harmonic orders are 4 for R/S and 6 for D.'),
      ('02_acceptance_harmonics','outputs/article_control_study/v6/figures/acceptance_and_harmonics','main',
       'Finite-time transverse retention at 1000 RF periods (10 ms), 100 kHz, mass 100000 u, charge +e, initial RF phase zero, positions uniform in a disk of radius 7.5 mm and velocities uniform in a disk with maximum transverse kinetic energy 5 eV. (a) Equal 250 V peaks: four independent Sobol scrambles, 1024 common states per model; field matching at 4 mm: eight scrambles, 2048 states per model. Matched peaks are R 250 V, S 353.5534 V, D 755.6575 V. S matches the leading R intensity; D matches the full angular-mean R intensity locally. (b) Full N48 versus leading-only fields uses the identical first four scrambles, 1024 states per model. Bars are 95% replica Student-t intervals, not FEM error bounds. Full and leading D use their respective full/leading normalization targets. A local match does not equate spatial profiles.'),
      ('03_normalization_phase','outputs/article_control_study/v6/figures/normalization_and_phase','main',
       'Sensitivity of 1000-RF retention on a fixed subset of four Sobol scrambles with 64 shared states per scramble (256 per scheme and condition). (a) Matching radii 2,4,6 mm at initial RF phase zero vary only the D peak; R/S stay at 250/353.5534 V. At 6 mm the paired R-D interval includes zero. (b) At a 4 mm matching radius, phases 0,90,180,270 degrees are checked separately. These four phases are not a uniform phase average. Bars are 95% replica Student-t intervals for retention, not deterministic numerical-error bounds; paired intervals are tabulated separately.'),
      ('04_chirp_robustness','outputs/article_control_study/v3/robustness_panel','main',
       'Held-out compensated-chirp controls at slow radii 4.5 and 5 mm, RF phases zero and 90 degrees, slow azimuth +22.5 degrees, zero slow velocity with leading micromotion matching, and ABC, ACB or alternating D drives. Compare a constant 100 kHz/250 V drive with a smooth change to 80 kHz/200 V at U/f constant. The panel comprises 17 constant/chirped pairs, including selected direct P4 and h35/h50 controls; all are retained to their specified horizons. Turning-radius changes are below the practical 0.1% criterion, with a maximum observed change 0.00224255%; micromotion increases by approximately 25%. The angular-response sign reverses in all four ABC/ACB radius/phase conditions. Uncertainty marks describe extraction/window or deterministic control sensitivity as indicated, not statistical ensemble confidence intervals. This is an orbit-transfer test, not a chirped ensemble-capture result.'),
      ('05_paired_angular_response','outputs/article_control_study/v4/paired_response','main',
       'Secondary paired angular-response diagnostic for compensated carrier sweeps, showing the leading n=4 field (left) and full N48 R field (right). F includes the current velocity correction and I additionally the fixed-position parameter derivative -partial_t a; RF denotes full RF dynamics. Each predicted change subtracts that model\'s own stationary control at the same orbit age. Upper panels show changes and lower panels absolute errors; dotted curves are secondary diagnostic thresholds based on deterministic sensitivity budgets, not statistical confidence intervals. Pointwise I errors on nonclosed changes are at most 0.303% for n=4 and 1.439% for N48. This diagnostic was introduced after a stationary bias was identified. The primary absolute-slope criterion passes only 4/17 transitions and must not be replaced by the better secondary result. Additional n=4+n=8 results are tabulated separately, not shown here.'),
      ('06_canonical_memory','outputs/article_control_study/v4/canonical_memory','main',
       'Mechanical (upper) and canonical (lower) angular momenta per unit mass for a pure rotating octupole under a compensated down-ramp lasting five initial slow periods. The shaded interval marks the frequency/amplitude ramp, not a closed down/up cycle. In the convention used here, P_theta=L_z-gamma*r^2/6 is the invariant of truncated model I. F omits the parameter-derivative force and develops a canonical drift. The RF diagnostic shows residual fast/extraction oscillations and approximate, not exact, agreement. This invariant is not imposed on anisotropic N48. Separate closed-cycle angle-memory results are in the supplied tables and text; they are not plotted in this figure.'),
      ('07_am_response_map','outputs/article_control_study/v5/map_am_map','main',
       'Discrete finite-pulse AM response at carrier 100 kHz, baseline 250 V, matched slow radius 4 mm, azimuth +22.5 degrees, zero slow velocity and RF phase zero. For each R/D orbit, alpha=f_AM*T takes 1,1.5,1.8,2,2.2,2.5,3,4 and modulation depth d takes 0.01,0.05,0.15; modulation phase is -pi/2. The envelope has 1T initial hold, 0.5T rise, 4T plateau, 0.5T fall and 2T final hold. Color represents 100*delta, delta=(G_AM-G_power)/G_const with G the final/initial averaged diagnostic energy ratio. The power control matches phase-mean U^2 at fixed time. There are 48 AM points plus eight controls; 20/48 meet the practical effect threshold and sensitivity criterion. Cells are evaluated points, not an interpolated resonance boundary. R/D horizons use equal slow-period counts, not equal physical times.'),
      ('08_am_transfer','outputs/article_control_study/v5/am_validation','main',
       'AM phase and transfer checks at depth 0.05 and the alpha=2.2 setting selected by the predeclared rule after the main map. Upper panels show phase dependence; lower panels show nominal and changed conditions. RF is represented by circles or bars, and crosses denote the radial model. Upper error bars add observed filter-window sensitivity and the selected numerical budget; they are not statistical confidence intervals or universal continuum-error bounds. The energy diagnostic is defined as in the AM map; it is not temperature. Five of six transfer conditions pass the original sign/10% criterion. Doubling R\'s plateau from 4T to 8T changes the excess from +88.686% to -17.485%, while D remains positive at +23.664%. All 84 main/control/validation RF trajectories remain within the aperture on their own horizons. This is coherent single-orbit energy control, not cooling or an increase of ensemble acceptance.'),
      ('S01_potential_profiles','outputs/article_control_study/v6/figures/matched_potential_profiles','supporting',
       'Leading frozen pseudopotential profiles of full N48 R/S/D at the 4 mm matching normalization. Lines show angular means and shading the angular ranges, normalized to the mean R potential at 4 mm. Leading R/S and D radial powers are 6 and 10. The scalar averaged profiles do not by themselves predict the full-RF finite-time acceptance or establish a barrier-based loss mechanism.'),
      ('S02_radial_chirp_laws','outputs/article_control_study/v2/matched_control_results','supporting',
       'Turning radii for constant, amplitude-only, ordinary and compensated chirps on matched slow starts at 4 mm. Reference f/U are 100 kHz/250 V; final values are 100 kHz/200 V, 80 kHz/250 V, and 80 kHz/200 V for the three changes. Ramp durations are T* or 5T*, T*=4.212237512382 ms, with a 1T* initial hold and 2T* final hold. R and D share physical times but not the same number of their own slow periods. Leading action-conservation predictions are approximate, and finite-speed agreement is not uniformly monotonic.'),
      ('S03_absolute_angular_limits','outputs/article_control_study/v4/mechanism_comparison','supporting',
       'Absolute angular slopes and coordinate discrepancies of the B/F/I effective approximations against full RF dynamics. The primary final absolute-slope criterion is met by I in only 4/17 transitions; steady-drive bias persists even in the pure order-4 field. This failed stronger test is retained alongside the successful secondary paired diagnostic. Deterministic extraction and mesh/step sensitivities are not statistical confidence intervals or continuum bounds.'),
      ('S04_radial_AM_model','outputs/article_control_study/v5/all_radial_comparison','supporting',
       'Full RF finite-pulse AM responses and an r^6/r^10 radial model calibrated only to previously measured constant-drive periods. The main-map energy-excess RMS errors against h50 RF are 0.679543 percentage points for R and 0.023191 for D; the D residual is below selected observed mesh sensitivity. The model describes the longer-pulse sign reversal but overpredicts the R 4.5 mm response (about 89.920% versus RF 73.016%). Joining lines guide the eye between evaluated frequencies and do not resolve an unmeasured band.'),
      ('S05_finite_survival','outputs/article_control_study/v6/figures/finite_time_survival','supporting',
       'Full-RF finite-time survival curves. (a) Primary matched ensemble: 2048 instantaneous physical starts per model, phase zero, matching radius 4 mm, horizon 1000 RF. (b) Fixed outcome-blind subset: 128 starts per model, followed to 3000 RF, with earlier exits absorbing. Between 1000 and 3000 RF, retained counts change R 112 to 112, S 29 to 28, D 75 to 72. These selected finite horizons do not demonstrate infinite stability; the smaller subset must not replace the primary ensemble denominator.'),
    ]
    main_figures=[];supporting=[]
    for name,source,role,caption in registry:
        if source:
            copy(source+'.png',f'trap_materials/figures/{name}.png')
            for ext in ('.pdf','.svg'):
                if (ROOT/(source+ext)).exists():copy(source+ext,f'trap_materials/figures/{name}{ext}')
        entry=dict(name=name+'.png',caption=caption,role=role)
        (main_figures if role=='main' else supporting).append(entry)
    write(figures/'info.json',main_figures);write(figures/'supporting_info.json',supporting)
    (RAW/'figure_captions.md').write_text('# Figure captions and roles\n\n'+
      '\n\n'.join(f"## {entry['name']} ({entry['role']})\n\n{entry['caption']}" for entry in main_figures+supporting)+'\n',encoding='utf-8')
    copy('paper_orchestra/trap_materials/verified_references.bib','templates/pre/references.bib')
    write(RAW/'source_index.json',dict(prepared=DATE,scope='Copies of completed scientific outputs; no new trajectory calculations or API calls',
         files=provenance,geometry_schematic_source=sources['geometry.json'],generator_sha256=sha(Path(__file__)),
         source_documents=[dict(path=f'docs/ARTICLE_CONTROL_STAGE{i}_RESULTS_RU.md',sha256=sha(ROOT/f'docs/ARTICLE_CONTROL_STAGE{i}_RESULTS_RU.md')) for i in range(1,7)]))
    # Layout proof derives its preamble from the actual template.
    preamble=(TEMPLATE/'template.tex').read_text().split('\\begin{document}')[0]
    preview=PACKAGE/'preview';preview.mkdir(exist_ok=True)
    body=r'''
\graphicspath{{../trap_materials/figures/}}
\begin{document}
\title{Layout validation for the twelve-electrode RF-trap manuscript}
\begin{abstract}
This layout proof checks the selected Physical Review E Regular Article
scaffold, equations, a data table, wide figures, and bibliography. It is not
the research manuscript. Numerical values are copied from completed simulations;
the proof introduces no new scientific result. The manuscript inputs and
the unfilled template are provided separately.
\end{abstract}
\maketitle
\section{Model and notation}
The same twelve electrodes support three-phase R, a standing-quadrature
control S, and alternating antiphase D. Radio-frequency confinement has an
established background~\cite{Paul1990}; high-frequency effective dynamics
and inertial-frame magnetic-like corrections also have prior
literature~\cite{Rahav2003,KirillovLevi2017,CoxLevi2017}.
For two unit-voltage field quadratures, the full equation is
\begin{equation}
 m\ddot{\bm r}=qU(t)[\bm E_c(\bm r)\cos\chi+\bm E_s(\bm r)\sin\chi],
 \label{eq:rf}
\end{equation}
where $\dot\chi=\Omega(t)=2\pi f(t)$. The leading frozen potential energy is
\begin{equation}
 \Psi=\frac{q^2 U^2}{4m\Omega^2}
 (|\bm E_c|^2+|\bm E_s|^2).
 \label{eq:psi}
\end{equation}
The compensated law $U/f=\mathrm{const}$ preserves
Eq.~\eqref{eq:psi}, while it need not preserve the full dynamics.
Figure~\ref{fig:geometry} checks a wide vector-origin schematic.
\begin{figure*}[t]
\includegraphics[width=\textwidth]{01_geometry.pdf}
\caption{Layout check of the saved electrode geometry and voltage
assignments. The 8 mm diagnostic aperture is dashed; the grounded
25 mm outer boundary lies outside the shown window. This is a schematic,
not a new field calculation.}
\label{fig:geometry}
\end{figure*}
\section{A checked numerical table}
Table~\ref{tab:retention} uses eight independent scrambled Sobol replicas
with 256 common starts each, at phase zero and a 1000 RF-period horizon.
The drive normalization matches field strength locally at 4 mm;
it does not equate complete potential profiles.
\begin{table}[b]
\caption{Matched finite-time retention. Intervals are replica Student-$t$
95\% intervals, not FEM systematic-error bounds.}
\label{tab:retention}
\begin{ruledtabular}
\begin{tabular}{lrrr}
Scheme & Retained & Fraction (\%) & Interval (\%) \\
R & 1775/2048 & 86.67 & [85.46,87.88] \\
S & 467/2048 & 22.80 & [21.66,23.95] \\
D & 1239/2048 & 60.50 & [59.67,61.32] \\
\end{tabular}
\end{ruledtabular}
\end{table}
\section{Scope of the eventual article}
Figure~\ref{fig:acceptance} checks an existing multi-panel image. The
article must keep normalization dependence, primary angular-model failures,
the secondary status of paired angular diagnostics, and the AM duration
sign reversal. Finite-orbit control is distinct from ensemble capture.
The authors will supply identities, affiliations, funding, the final data
statement and a disclosure describing actual AI assistance.
\begin{figure*}[t]
\includegraphics[width=\textwidth]{02_acceptance_harmonics.png}
\caption{Layout check of the completed acceptance and harmonic-ablation
plot. The left panel compares 1024 equal-peak states per scheme with 2048
matched states; the right panel uses the identical 1024-state subset for
full versus leading-mode fields. Bars are statistical replica intervals.}
\label{fig:acceptance}
\end{figure*}
\bibliography{references}
\end{document}
'''
    (preview/'pre_layout_check.tex').write_text(preamble+body,encoding='utf-8')
    print(json.dumps(dict(main_figures=len(main_figures),supporting_figures=len(supporting),copied_sources=len(provenance),
                         claim_cells=len(ledger),API_calls=0,trajectory_runs=0)),flush=True)

if __name__=='__main__':main()
