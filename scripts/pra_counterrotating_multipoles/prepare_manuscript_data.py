"""H: audited claims first, then traceable numbers, tables and vector figures."""
from __future__ import annotations
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import run_pilot as c
from acceptance_integral import acceptance_probability,standing_barrier
ROOT=c.ROOT;BASE=c.BASE;ART=ROOT/'article/pra_counterrotating_multipoles';OUT=BASE/'manuscript'
D=BASE/'synthetic/analysis';E=BASE/'geometry_fem';F=BASE/'ablation_replication/analysis';G=BASE/'remaining_claims/analysis';B=BASE/'analysis/theory'
COLORS=['#2166ac','#b2182b','#4d9221','#762a83','#a6611a','#222222']
PAIRS=[(2,3),(2,4),(3,6),(4,8),(4,12),(6,12)]
INPUTS={
 'synthetic_effects':D/'paired_effects_qualified.csv','synthetic_cases':D/'cases.csv','synthetic_models':D/'model_comparison_by_regime.csv',
 'synthetic_cap':D/'cap64_aggregated.csv','synthetic_phase':D/'phase_results.csv','synthetic_audit':D/'stage_D_audit.json',
 'ablation_effects':F/'paired_effects_qualified.csv','ablation_fields':F/'field_summary.csv','ablation_individual':F/'individual_outcomes.csv',
 'geometry_coefficients':E/'field_analysis/coefficients.csv','geometry_barriers':E/'field_analysis/barrier_controls.csv',
 'geometry_replicates':E/'analysis/RF_replicates.csv','geometry_pairs':E/'analysis/paired_R_minus_S.csv',
 'geometry_MFS':E/'archive_comparison/MFS_FEM.csv','geometry_audit':E/'analysis/stage_E_audit.json',
 'MFS_17':ROOT/'outputs/geometry_mechanism/geometry_mechanism_v2/geometry_summary.csv',
 'survival':G/'survival_horizons.csv','survival_steps':G/'survival_steps.csv','late_loss':G/'survival_late_losses.csv',
 'M3':G/'M3_factorial_summary.csv','M3_control':G/'M3_numerical_controls.csv','hardware':G/'hardware_250V.csv',
 'hardware_pairs':G/'hardware_250V_paired.csv','map':G/'map_summary.csv','G_audit':G/'stage_G_audit.json',
 'acceptance':B/'acceptance_grid.csv','barriers':B/'barriers_beta_0_3.csv',
 'field':BASE/'fields/legacy_fields.json','protocol':BASE/'configs/protocol.json',
 'theory':ROOT/'scripts/pra_counterrotating_multipoles/theory/general_derivation.tex','novelty':ROOT/'NOVELTY_MATRIX.md',
 'references':ROOT/'article/long_time_confinement/references.bib'}


def csvout(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(c.csv_data(rows))


def interval(values):
    a=np.asarray(values,float);mean=float(a.mean());half=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/math.sqrt(len(a)));return mean,mean-half,mean+half


def sources():
    # G's frozen audit pins A--F. Each H scientific input is checked against
    # a parent manifest, rather than merely hashing whatever is now on disk.
    names={'A':'MANIFEST_SHA256.json','B':'analysis/theory/MANIFEST_SHA256_theory.json','C':'pilot/MANIFEST_SHA256_stage_C.json',
        'D':'synthetic/MANIFEST_SHA256_stage_D.json','E':'geometry_fem/MANIFEST_SHA256_stage_E.json','F':'ablation_replication/MANIFEST_SHA256_stage_F.json',
        'G':'remaining_claims/MANIFEST_SHA256_stage_G.json'}
    expected=c.read_json(G/'stage_G_audit.json')['parent_manifests'];expected['G']='d23a974365342fb071beecc408d7ccdf7625b268071269986e98afacb1569626'
    manifests={}
    for label,rel in names.items():
        p=BASE/rel
        if c.sha(p)!=expected[label]:raise RuntimeError('Frozen parent manifest changed: '+label)
        manifests[label]=c.read_json(p)
    baseline_inventory=c.read_csv(BASE/'input_inventory.csv')
    if c.sha(BASE/'input_inventory.csv')!=manifests['A']['input_inventory.csv']['sha256']:raise RuntimeError('A source inventory changed')
    inventory={}
    for key,path in INPUTS.items():
        digest=c.sha(path);rel=path.relative_to(ROOT).as_posix();verified=[]
        for label,manifest in manifests.items():
            item=manifest.get(rel) or (manifest.get(path.relative_to(BASE).as_posix()) if path.is_relative_to(BASE) else None)
            if item:
                if item['sha256']!=digest:raise RuntimeError('Frozen scientific input changed: '+rel)
                verified.append(label)
        legacy=next((x for x in baseline_inventory if x.get('path')==rel),None)
        if legacy:
            if legacy['sha256']!=digest:raise RuntimeError('Baseline source changed: '+rel)
            verified.append('A_input_inventory')
        if not verified and key not in ('references',):raise RuntimeError('Input has no parent provenance: '+key)
        inventory[key]=dict(path=rel,sha256=digest,verified_parent_manifests=verified or ['legacy bibliography, already checked during B'])
    c.atomic_json(OUT/'analysis/input_provenance.json',dict(inputs=inventory,parent_manifest_sha256=expected))
    return {key:c.read_csv(path) for key,path in INPUTS.items() if path.suffix=='.csv'}


def claims():
    rows=[]
    entries=[
     ('H01','Averaged quadrature identity','SUPPORTED_ANALYTIC','B: general_derivation; identity_audit','main Sec. II; SM S1','Leading high-frequency harmonic field; opposite families cancel, terms within a family remain.'),
     ('H02','Central aperture theorem and nested blocked sets','SUPPORTED_ANALYTIC','B: general_derivation; theory_audit','main Sec. III; SM S2','Two pure opposite orders; fixed leading amplitude and identical centre state. Boundary equality is contact, not outward escape.'),
     ('H03','Explicit uniform-area centre measure','SUPPORTED_ANALYTIC','B: acceptance_grid; tests','main Sec. III; SM S3','Specified independent disk measure; saturation limits strict gain; no fixed-lab or exact RF theorem.'),
     ('H04','Six-pair RF verification and breakdown','SUPPORTED_WITH_LIMITS','D: paired_effects_qualified; cap64_aggregated','main Sec. IV; SM S4-S5','Pointwise scramble CIs; full supplied negative results kept; averaged monotonicity does not imply RF monotonicity.'),
     ('H05','Twelve-electrode realization','SUPPORTED_WITH_NATIVE_LIMITS','E: coefficients; minimax; RF_replicates','main Sec. V; SM S6','Collisionless 2D ideal geometry; N48 is not exact native P4; no experimental or engineering optimization claim.'),
     ('H06','Independent n8 replication','SUPPORTED_WITH_PROFILE_LIMITS','F: individual_outcomes; paired_effects_qualified','main Sec. VI; SM S7','Primary independent 12 new scrambles; original 4 and combined 16 shown distinctly; full/two not declared equivalent.'),
     ('H07','Four-radius geometric trend','SUPPORTED_AT_FOUR_RADII','E: field_analysis; archive_comparison','main Sec. VII; SM S6','Four FEM radii; other thirteen remain MFS only. Native sensitive profiles do not certify every individual fate.'),
     ('H08','Long finite-time survival','SUPPORTED_FINITE_HORIZON','G: survival_steps; checkpoints; late_loss','SM S9','Actual exits and right censoring; eight-scramble jackknife; no infinite-time inference.'),
     ('H09','M3 prediction of complete device ensemble','RESTRICTED_DIAGNOSTIC','G: M3_factorial_summary','SM S8','S full: 284/1024 domain unknown; bounds retained; partial combinations diagnostic only.'),
     ('H10','Full production map','NOT_CLAIMED','G: map_summary; map_extension_decision','SM S10','Only 15 selected nodes checked; all other projected/Yoshida nodes remain exploratory.'),
     ('H11','R superior to D at 250 V','NOT_SUPPORTED','G: hardware_250V_paired','SM S10','R-D CI includes zero; different fields/depths; no general superiority.'),
     ('H12','World priority of a new confinement principle','NOT_CLAIMED','B: NOVELTY_MATRIX; literature_sources','main introduction; SM S11','Standard averaging/central mechanics established. Three required sources abstract-only; no universal-priority statement.')]
    for cid,claim,status,evidence,location,limit in entries:rows.append(dict(claim_id=cid,claim=claim,status=status,evidence=evidence,manuscript_location=location,scope_and_limitation=limit))
    csvout(BASE/'claims_audit.csv',rows);csvout(OUT/'analysis/claims_audit.csv',rows)


def numbers(data):
    macros={};trace={}
    def add(name,value,places,source,field):
        macros[name]=f'{float(value):.{places}f}' if places>=0 else str(int(value));trace[name]=dict(value=float(value),formatted=macros[name],source=source,field=field,decimal_places=places)
    effects=data['ablation_effects']
    for label,prefix in [('R_two_minus_n4','RNew'),('S_two_minus_n4','SNew'),('R_full_minus_no8','RFullNew'),('S_full_minus_no8','SFullNew'),('R_full_minus_two','RResidual'),('S_full_minus_two','SResidual')]:
        x=next(x for x in effects if x['contrast']==label and x['cohort']=='independent_new_12')
        for suffix,key in [('', 'delta_pp'),('Low','CI95_low_pp'),('High','CI95_high_pp')]:add(prefix+suffix,x[key],2,'ablation_effects',label+':'+key)
    for x in data['late_loss']:
        for suffix,key,factor,places in [('Late','conditional_loss',100,3),('LateLow','CI95_low',100,3),('LateHigh','CI95_high',100,3),('LateCount','late_losses',1,-1),('LateDenom','denominator',1,-1)]:add(x['scheme']+suffix,float(x[key])*factor,places,'late_loss',x['scheme']+':'+key)
    for x in data['survival']:
        if int(x['N_RF'])==100000:add(x['scheme']+'Survival',100*float(x['fraction']),2,'survival',x['scheme']+':fraction at 100000')
    for suffix,key in [('', 'delta_pp'),('Low','CI95_low_pp'),('High','CI95_high_pp')]:
        x=next(x for x in data['hardware_pairs'] if x['contrast']=='R-D');add('HardwareRD'+suffix,x[key],2,'hardware_pairs','R-D:'+key)
    # Programmatic cross-check of F paired differences and CI from raw IDs.
    raw=data['ablation_individual'];index={(x['scheme'],x['variant'],int(x['id'])):x['status']=='retained' for x in raw}
    for x in effects:
        if x['cohort']!='independent_new_12':continue
        values=[]
        for rep in range(4,16):
            values.append(100*sum(index[x['treatment_scheme'],x['treatment_variant'],i]-index[x['baseline_scheme'],x['baseline_variant'],i] for i in range(256*rep,256*(rep+1)))/256)
        computed=interval(values)
        if not np.allclose(computed,[float(x[k]) for k in ('delta_pp','CI95_low_pp','CI95_high_pp')],rtol=0,atol=2e-12):raise RuntimeError('F numbers/individual outcomes disagree')
    # Preserve complete data tables used for every displayed plot and number.
    for key,path in INPUTS.items():
        if path.suffix in ('.csv','.json'):
            target=ART/'data'/f'{key}{path.suffix}';target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
    (ART/'numbers.tex').write_text('% Generated from frozen B--G data; see data/numbers_provenance.json\n'+''.join('\\newcommand{\\'+k+'}{'+v+'}\n' for k,v in macros.items()),encoding='utf-8')
    c.atomic_json(ART/'data/numbers_provenance.json',trace)
    c.atomic_json(OUT/'analysis/numbers_audit.json',dict(status='PASS',macros=len(macros),independent_F_contrasts_recomputed=sum(x['cohort']=='independent_new_12' for x in effects),rounding='explicit decimal precision; floating values retained in provenance'))


def save(fig,stem,sources,caption,role,registry):
    folder=ART/'figures';folder.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','svg','png'):fig.savefig(folder/f'{stem}.{ext}',dpi=240,metadata={'Creator':'V5 reproducible manuscript figures'} if ext=='pdf' else None)
    from PIL import Image,ImageOps
    ImageOps.grayscale(Image.open(folder/f'{stem}.png')).save(OUT/'review'/f'{stem}_gray.png')
    plt.close(fig)
    registry.append(dict(stem=stem,role=role,pdf='figures/'+stem+'.pdf',svg='figures/'+stem+'.svg',png='figures/'+stem+'.png',source_keys=';'.join(sources),caption=caption,
        source_sha256=';'.join(c.sha(INPUTS[k]) for k in sources)))


def figures(data):
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':9,'legend.fontsize':6.8,'xtick.labelsize':7,'ytick.labelsize':7,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','lines.linewidth':1.2})
    (OUT/'review').mkdir(parents=True,exist_ok=True);reg=[]
    fig,ax=plt.subplots(1,3,figsize=(7.1,2.4),layout='constrained');rho=np.linspace(0,1,201)
    for beta,color,ls in [(0,'.5','--'),(.65892,COLORS[0],'-'),(1,COLORS[1],':')]:ax[0].plot(rho,rho**6+beta**2*rho**14,color=color,ls=ls,label=rf'$\beta={beta:g}$')
    ax[0].set(xlabel=r'$\rho=r/R$',ylabel=r'$\Psi/E_*$',title='(a) Counter-rotating (4,8)');ax[0].legend(frameon=False)
    beta=np.linspace(0,3,301);ax[1].plot(beta,1+beta**2,color=COLORS[0],label='Counter-rotating')
    ax[1].plot(beta,[standing_barrier(4,8,b)['global_barrier'] for b in beta],color=COLORS[1],ls='--',label='Standing minimax')
    ax[1].axhline(1,color='.6',lw=.7);ax[1].set(xlabel=r'$\beta$',ylabel=r'$B/E_*$',title='(b) Global barrier, (4,8)');ax[1].legend(frameon=False)
    curve=[]
    for (p,n),color,ls,mark in zip(PAIRS,COLORS,['-','--',':','-.','-','--'],['o','s','^','v','D','x']):
        beta=np.linspace(0,1.3,101);values=[acceptance_probability(p,n,float(b),1,order=128) for b in beta]
        ax[2].plot(beta,100*np.array(values),color=color,ls=ls,marker=mark,markevery=25,ms=2,label=f'({p},{n})')
        curve.extend(dict(p=p,n=n,beta=float(b),eta=1.,P_av=float(v)) for b,v in zip(beta,values))
    csvout(ART/'data/theory_curves.csv',curve);ax[2].set(xlabel=r'$\beta$',ylabel=r'$P_{\rm av}$ (%)',title=r'(c) $\eta=1,\ \rho_i=0.9375$');ax[2].legend(frameon=False,ncol=2)
    save(fig,'fig1_theory',['acceptance','barriers','theory'],'Central potentials, global standing minimax, and prescribed uniform-area centre measure.','main',reg)
    effects=data['synthetic_effects'];fig,axes=plt.subplots(2,3,figsize=(7.1,4.2),layout='constrained')
    for ax,(p,n) in zip(axes.flat,PAIRS):
        for gs,col,mark,off in [(.5,COLORS[0],'o',-.015),(1.,COLORS[1],'s',.015)]:
            rr=sorted([x for x in effects if int(x['p'])==p and int(x['n'])==n and float(x['g_scale'])==gs and float(x['eta'])==1 and x['launch_protocol']=='fixed_centre'],key=lambda x:float(x['beta']))
            xx=np.array([float(x['beta']) for x in rr]);yy=np.array([float(x['delta_RF_pp']) for x in rr]);lo=np.array([float(x['CI95_RF_low_pp']) for x in rr]);hi=np.array([float(x['CI95_RF_high_pp']) for x in rr])
            ax.errorbar(xx+off,yy,yerr=[yy-lo,hi-yy],fmt=mark,color=col,capsize=2,ms=3,label=rf'RF $g/g_{{ref}}={gs:g}$')
        bb=np.linspace(0,1,101);baseline=acceptance_probability(p,n,0,1,order=128)
        ax.plot(bb,[100*(acceptance_probability(p,n,float(b),1,order=128)-baseline) for b in bb],color='.25',ls='--',lw=1,label='Analytic measure')
        ax.axhline(0,color='.6',lw=.6);ax.set(title=f'({p},{n})',xlabel=r'$\beta$',ylabel='Gain (pp)',xticks=[0,.25,.65892,1],xticklabels=['0','.25','.659','1'])
    axes[0,0].legend(frameon=False,fontsize=5.8)
    save(fig,'fig2_general_rf',['synthetic_effects','acceptance'],'Finite-horizon RF gain versus the analytic blocked-measure gain, six pairs, eta=1; pointwise four-scramble CIs.','main',reg)
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.7),layout='constrained');ax=axes[0]
    for j in range(12):
        theta=2*np.pi*j/12;x,y=10*np.cos(theta),10*np.sin(theta);ax.add_patch(Circle((x,y),1.5,facecolor=[COLORS[0],COLORS[1],'.65'][j%3],edgecolor='k',lw=.5));ax.text(1.2*x,1.2*y,'ABC'[j%3],ha='center',va='center',fontsize=7)
    ax.add_patch(Circle((0,0),8,fill=False,ls='--',lw=.8,color='.3'));ax.set(xlim=(-14,14),ylim=(-14,14),aspect='equal',xlabel='x (mm)',ylabel='y (mm)',title='(a) Twelve rods; aperture R = 8 mm')
    fields=c.read_json(INPUTS['field']);ax=axes[1]
    for scheme,col,mark in [('R',COLORS[0],'o'),('S',COLORS[1],'s'),('D','.35','^')]:
        field=fields[f'P4_h50_{scheme}_full'];co=np.array(field['cosine_real'])+1j*np.array(field['cosine_imag']);si=np.array(field['sine_real'])+1j*np.array(field['sine_imag']);nn=np.arange(len(co));amp=nn*np.sqrt(abs(co)**2+abs(si)**2);lead=4 if scheme in 'RS' else 6;amp/=amp[lead]
        ax.semilogy(nn[1:],np.maximum(amp[1:],1e-16),mark,ms=2.3,color=col,label=scheme,fillstyle='none' if scheme=='S' else 'full')
    ax.set(xlabel='Spatial order n',ylabel='Relative field amplitude at R',title='(b) All N48 coefficients',ylim=(1e-16,3),xlim=(0,49));ax.legend(frameon=False,ncol=3)
    save(fig,'fig3_device_spectrum',['field'],'Twelve rods, phase classes and absorbing aperture; full field spectra normalized to each drive leading amplitude.','main',reg)
    fig,ax=plt.subplots(figsize=(7.1,2.5),layout='constrained');names=['R_two_minus_n4','R_full_minus_no8','S_two_minus_n4','S_full_minus_no8'];labels=['R: two - n4','R: full - no8','S: two - n4','S: full - no8']
    for cohort,col,mark,dy in [('original_4','.6','s',-.18),('independent_new_12',COLORS[0],'o',0),('combined_16','.15','^',.18)]:
        rr=[next(x for x in data['ablation_effects'] if x['contrast']==name and x['cohort']==cohort) for name in names];yy=np.array([float(x['delta_pp']) for x in rr]);lo=np.array([float(x['CI95_low_pp']) for x in rr]);hi=np.array([float(x['CI95_high_pp']) for x in rr]);ax.errorbar(yy,np.arange(4)+dy,xerr=[yy-lo,hi-yy],fmt=mark,color=col,ms=3,capsize=2,label=cohort.replace('_',' '))
    ax.axvline(0,color='.5',lw=.8);ax.set(yticks=range(4),yticklabels=labels,xlabel='Retention difference (percentage points)');ax.invert_yaxis();ax.legend(frameon=False,loc='center',bbox_to_anchor=(.56,.52))
    save(fig,'fig4_replication',['ablation_effects','ablation_individual'],'Harmonic interventions on common lab starts: original four, independent twelve and pooled sixteen scrambles are distinct.','main',reg)
    fig,ax=plt.subplots(1,3,figsize=(7.1,2.6),layout='constrained');old=sorted(data['MFS_17'],key=lambda x:float(x['rod_mm']))
    ax[0].plot([float(x['rod_mm']) for x in old],[2*float(x['ratio']) for x in old],ls='--',color='.6',label='MFS, 17 radii')
    for h,col,mark in [(50,COLORS[0],'o'),(35,COLORS[1],'x')]:
        rr=sorted([x for x in data['geometry_coefficients'] if int(x['mesh_um'])==h],key=lambda x:float(x['rod_radius_mm']));ax[0].plot([float(x['rod_radius_mm']) for x in rr],[float(x['beta_abs']) for x in rr],mark,color=col,ms=4,label=f'FEM h{h}')
    ax[0].set(ylabel=r'$\beta=2|c_8/c_4|$',title='(a) Geometric harmonics');ax[0].legend(frameon=False,fontsize=6)
    for scheme,col,mark in [('R',COLORS[0],'o'),('S',COLORS[1],'s')]:
        rr=sorted([x for x in data['geometry_barriers'] if x['scheme']==scheme],key=lambda x:float(x['rod_radius_mm']));ax[1].plot([float(x['rod_radius_mm']) for x in rr],[float(x['minimax_h35_eV']) for x in rr],mark,color=col,label=f'{scheme} FEM')
        rr=sorted([x for x in data['geometry_MFS'] if x['scheme']==scheme],key=lambda x:float(x['rod_radius_mm']));ax[1].plot([float(x['rod_radius_mm']) for x in rr],[float(x['MFS_same_polar_minimax_eV']) for x in rr],'x',color=col,label=f'{scheme} MFS')
        rr=[]
        for rod in (.3,.6,1.5,1.9):
            rows=[x for x in data['geometry_replicates'] if x['scheme']==scheme and int(x['mesh_um'])==35 and float(x['rod_radius_mm'])==rod];v,lo,hi=interval([100*int(x['retained'])/256 for x in rows]);rr.append((rod,v,lo,hi))
        ax[2].errorbar([x[0] for x in rr],[x[1] for x in rr],yerr=[[x[1]-x[2] for x in rr],[x[3]-x[1] for x in rr]],fmt=mark,color=col,ms=3,capsize=2,label=scheme)
    ax[1].set(ylabel='Minimax barrier (eV)',title='(b) Full-field connectivity');ax[1].legend(frameon=False,fontsize=5.5,ncol=2)
    ax[2].set(ylabel='RF retention (%)',ylim=(0,100),title='(c) Full-complex FEM h35');ax[2].legend(frameon=False)
    for a in ax:a.set_xlabel('Rod radius (mm)')
    save(fig,'fig5_geometry',['geometry_coefficients','geometry_barriers','geometry_replicates','geometry_MFS','MFS_17'],'Independent four-radius FEM check against MFS, full-field barriers and common-start RF retention.','main',reg)
    # Supplementary figures are regenerated from G tables, not screenshots.
    fig,ax=plt.subplots(figsize=(7.1,2.7),layout='constrained')
    for scheme,col,ls in [('R',COLORS[0],'-'),('S',COLORS[1],'--'),('D','.35',':')]:
        rr=[x for x in data['survival_steps'] if x['scheme']==scheme and float(x['time_RF'])>=1];ax.step([float(x['time_RF']) for x in rr],[100*float(x['survival_lower']) for x in rr],where='post',color=col,ls=ls,label=scheme)
    ax.set(xscale='log',xlabel='RF periods',ylabel='Survival (%)',xlim=(1,1e5),ylim=(0,100));ax.legend(frameon=False)
    save(fig,'figS1_survival',['survival_steps','survival'],'Actual first-exit steps in the frozen 2048-start N48 cohort; finite-horizon right censoring.','supplement',reg)
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.8),layout='constrained')
    for ax,variant in zip(axes,('n4','full')):
        for j,(p,v,e) in enumerate([(p,v,e) for p in (0,1) for v in (0,1) for e in (0,1)]):
            for scheme,col,dy in [('R',COLORS[0],-.12),('S',COLORS[1],.12)]:
                x=next(x for x in data['M3'] if x['scheme']==scheme and x['variant']==variant and int(x['position_correction'])==p and int(x['velocity_correction'])==v and int(x['lab_event'])==e)
                lo,hi=100*float(x['retention_lower']),100*float(x['retention_upper']);ax.plot([lo,hi],[j+dy]*2,color=col,lw=2);ax.scatter(lo,j+dy,s=8,color=col,label=scheme if j==0 else None)
        ax.set(yticks=range(8),yticklabels=[f'{p}{v}{e}' for p in (0,1) for v in (0,1) for e in (0,1)],xlabel='Retention bounds (%)',title=variant,xlim=(0,100));ax.invert_yaxis();ax.legend(frameon=False,loc='center')
    save(fig,'figS2_M3',['M3','M3_control'],'Position/velocity/lab-event factorial diagnostics; intervals are unknown bounds, not sampling CIs.','supplement',reg)
    csvout(ART/'FIGURE_MANIFEST.csv',reg)
    (ART/'FIGURE_CAPTIONS_EN.md').write_text('\n\n'.join(f"{x['stem']}: {x['caption']}" for x in reg)+'\n',encoding='utf-8')


def tables(data):
    folder=ART/'tables';folder.mkdir(exist_ok=True)
    def longtable(name,headers,rows,align):
        body='\\begin{longtable}{'+align+'}\n\\toprule\n'+' & '.join(headers)+' \\\\\n\\midrule\n\\endhead\n'
        body+=''.join(' & '.join(map(str,row))+' \\\\\n' for row in rows)+'\\bottomrule\n\\end{longtable}\n'
        (folder/name).write_text(body,encoding='utf-8')
    rows=[]
    for x in sorted(data['synthetic_effects'],key=lambda x:(float(x['g_scale']),x['launch_protocol'],int(x['p']),int(x['n']),float(x['eta']),float(x['beta']))):
        rows.append([f"{x['p']},{x['n']}",f"{float(x['beta']):.3f}",x['g_scale'],x['eta'],'C' if x['launch_protocol']=='fixed_centre' else 'L',f"{float(x['delta_RF_pp']):.2f}",f"[{float(x['CI95_RF_low_pp']):.2f}, {float(x['CI95_RF_high_pp']):.2f}]",{'positive':'+','negative':'--','unresolved_scramble':'CI','unresolved_below_control_resolution':'num'}[x['interpretation']]])
    longtable('synthetic_contrasts.tex',['$p,n$','$\\beta$','$g/g_{ref}$','$\\eta$','Launch','$\\Delta_{RF}$ (pp)','95\\% CI (pp)','Class'],rows,'rrrrcrrc')
    rows=[]
    for x in data['ablation_effects']:
        if x['cohort']!='independent_new_12':continue
        rows.append([x['contrast'].replace('_',r'\_'),f"{float(x['delta_pp']):.3f}",f"[{float(x['CI95_low_pp']):.3f}, {float(x['CI95_high_pp']):.3f}]",x['rescued'],x['lost'],f"{float(x['numerical_control_scale_pp']):.3f}"])
    longtable('ablation_new.tex',['Contrast','$\\Delta$ (pp)','95\\% CI (pp)','Rescued','Lost','Control (pp)'],rows,'lrrrrr')
    rows=[[x['scheme'],x['N_RF'],x['retained'],f"{100*float(x['fraction']):.3f}",f"[{100*float(x['CI95_low']):.3f}, {100*float(x['CI95_high']):.3f}]"] for x in data['survival']]
    longtable('survival.tex',['Scheme','RF periods','Retained /2048','Fraction (\\%)','95\\% CI (\\%)'],rows,'lrrrr')
    rows=[]
    for x in data['M3']:
        flags=''.join(x[k] for k in ('position_correction','velocity_correction','lab_event'))
        rows.append([x['scheme'],x['variant'],flags,x['retained'],x['escaped'],x['unknown'],f"[{100*float(x['retention_lower']):.2f}, {100*float(x['retention_upper']):.2f}]"])
    longtable('M3_factorial.tex',['Scheme','Field','Flags','Retained','Escaped','Unknown','Bounds (\\%)'],rows,'llcrrrr')


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--numbers-only',action='store_true');args=parser.parse_args()
    ART.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    claims();data=sources();numbers(data)
    if args.numbers_only:print('Source provenance and numbers rechecked',flush=True);return
    figures(data);tables(data)
    shutil.copyfile(INPUTS['references'],ART/'references.bib')
    print('H claims, source provenance, numbers, 7 figures x PDF/SVG/PNG and tables prepared',flush=True)


if __name__=='__main__':main()
