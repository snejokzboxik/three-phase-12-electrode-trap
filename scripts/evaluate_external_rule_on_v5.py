"""Frozen-chi retrospective transfer to existing V5 fixed-centre RF outcomes.

No refitting, RF integration, change of denominator or modification of V5.
Case means are descriptive across correlated parameter cells, not population CIs.
"""
from __future__ import annotations
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
from three_phase_trap.external_spectral import effective_radii,radial_predictions
import merge_external_multipoles as m
OUT=m.OUT;AN=m.AN;V5=m.V5


def main():
    source=V5/'synthetic/analysis/individual_outcomes.csv';manifest=m.js(V5/'synthetic/MANIFEST_SHA256_stage_D.json')
    if m.sha(source)!=manifest[source.relative_to(ROOT).as_posix()]['sha256']:raise ValueError('Frozen V5 outcomes changed')
    if m.js(m.V10/'protocol.json')['chi']!=.244:raise ValueError('Threshold is not the fixed imported value')
    grouped=defaultdict(list);metadata={};excluded=0
    with source.open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):
            if row['launch_protocol']!='fixed_centre':excluded+=1;continue
            if row['status_rf'] not in {'retained','escaped','initial_exit'}:raise ValueError('Unresolved V5 row requires separate bounds')
            key=row['case_id'];metadata[key]=row
            grouped[key].append((int(row['id']),*[float(row[k]) for k in ('centre_x','centre_y','centre_vx_tau','centre_vy_tau')],row['status_rf']=='retained',int(row['energetic_class'])))
    spec=dict(scope='Retrospective transfer, not prospective holdout or refit',chi_star=.244,source_sha256=m.sha(source),
        imported_threshold_source_sha256=m.sha(m.V10/'protocol.json'),excluded_fixed_lab=excluded,case_records=len(grouped),
        frozen_parameter_policy='Apply all fixed-centre rows without selection on RF outcome; subgroup by coupling/phase after calculation.',
        adapter_sha256=m.sha(ROOT/'src/three_phase_trap/external_spectral.py'))
    m.write('V5_transfer_design.json',spec)
    reps=[];individual=[];margin_mismatches=0
    for key,rr in grouped.items():
        x=metadata[key];p=int(x['p']);beta=float(x['beta']);n=int(x['n']) if x['n'] else p+1;g=float(x['g']);eta=float(x['eta']);gs=float(x['g_scale']);phase=float(x['phase_rad'])
        if beta==0:n=p+1
        terms=[[p,0.,g,0.,0.],[n,0.,0.,0.,-g*beta]]
        data=np.asarray(rr,float);states=data[:,1:5].copy();states[:,2:]/=g*math.sqrt(eta)
        predictions=radial_predictions(terms,g,eta,states,.244);radii=effective_radii(terms,.244);rf=data[:,5].astype(bool)
        margin_mismatches+=int(np.sum((data[:,6]!=0)&(predictions[0]!=(data[:,6]>0))))
        regime='phase_control' if phase!=0 else 'main_g0p5_g1' if gs<=1 else 'strong_g'+str(gs)
        record=dict(case_id=key,p=p,n=x['n'],beta=beta,g=g,g_scale=gs,eta=eta,phase_rad=phase,replicate=int(x['replicate']),regime=regime,points=len(rr),
            RF_retained=int(rf.sum()),RF_pct=100*float(rf.mean()),bare_pct=100*float(predictions[0].mean()),micro_pct=100*float(predictions[1].mean()),
            frozen_chi_pct=100*float(predictions[2].mean()),a_mu=radii[1],a_eff=radii[2])
        reps.append(record)
        for j,r in enumerate(rr):individual.append(dict(case_id=key,id=r[0],RF_retained=int(rf[j]),bare=int(predictions[0,j]),micro=int(predictions[1,j]),frozen_chi=int(predictions[2,j])))
    if margin_mismatches:raise ValueError('Bare criterion does not reproduce V5 analytic labels')
    conditions=defaultdict(list)
    for row in reps:conditions[tuple(row[k] for k in ('p','n','beta','g','g_scale','eta','phase_rad','regime'))].append(row)
    cases=[]
    for key,rr in conditions.items():
        x=rr[0];points=sum(r['points'] for r in rr)
        record={k:x[k] for k in ('p','n','beta','g','g_scale','eta','phase_rad','regime')};record.update(replicates=len(rr),points=points)
        for col in ('RF_pct','bare_pct','micro_pct','frozen_chi_pct'):record[col]=float(np.average([r[col] for r in rr],weights=[r['points'] for r in rr]))
        for model in ('bare','micro','frozen_chi'):record[model+'_error_pp']=record[model+'_pct']-record['RF_pct']
        cases.append(record)
    metrics=[]
    for name in ['all',*sorted({x['regime'] for x in cases})]:
        rr=cases if name=='all' else [x for x in cases if x['regime']==name]
        record=dict(regime=name,cases=len(rr),points=sum(x['points'] for x in rr),interpretation='Equal case weight; related conditions/shared starts; descriptive, not a population CI')
        for model in ('bare','micro','frozen_chi'):
            record['MAE_'+model+'_pp']=float(np.mean([abs(x[model+'_error_pp']) for x in rr]));record['max_'+model+'_pp']=max(abs(x[model+'_error_pp']) for x in rr)
        metrics.append(record)
    m.write('V5_transfer_replicates.csv',reps);m.write('V5_transfer_cases.csv',cases);m.write('V5_transfer_metrics.csv',metrics);m.write('V5_transfer_individual.csv',individual)
    m.write('V5_transfer_audit.json',dict(status='PASS_WITH_RETROSPECTIVE_LIMITS',case_records=len(reps),parameter_conditions=len(cases),outcomes=len(individual),
        bare_margin_label_mismatches=margin_mismatches,excluded_fixed_lab=excluded,chi_star=.244,refitting=False,new_RF=0,
        main_grid_outcomes=sum(x['points'] for x in cases if x['regime']=='main_g0p5_g1'),metrics=metrics,
        qualification='Central spectral surrogate transferred unchanged to previously frozen V5. This is retrospective model evaluation, not reclassification of RF fates, proof of RF stability or independent parameter-cell sampling.'))
    print(json.dumps(metrics,indent=2),flush=True)


if __name__=='__main__':main()
