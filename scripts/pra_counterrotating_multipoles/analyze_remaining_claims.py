"""Stage G claim checks. Bounds preserve all unresolved IDs in denominators."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import t
import run_remaining_claims as r
import ablation_statistics as stat
c=r.c;OUT=r.OUT;ROOT=r.ROOT;BASE=r.BASE
HORIZONS=(1000,3000,10000,30000,100000)
KNOWN={'retained','escaped','initial_exit'}


def write(name,rows):
    c.atomic_json(OUT/'analysis'/name,rows) if name.endswith('.json') else r.f.frozen(OUT/'analysis'/name,c.csv_data(rows))


def paired(x,y,nrep=4):
    def norm(data,rep):return {i:(v if v in KNOWN else 'numerical_error') for i,v in data.items() if i//256==rep}
    reps=[dict(replicate=k,**stat.paired_replicate(norm(x,k),norm(y,k))) for k in range(nrep)]
    return stat.summarize(reps),reps


def map_analysis():
    cases=[x for reg in r.registries() for x in reg['cases'] if x['kind']=='map']
    original=c.read_csv(BASE/'map_nodes.csv');old={int(x['case']):x for x in c.read_csv(r.V3/'scan_summary.csv')}
    raw={}
    for path in sorted(r.V3.glob('rf_64_*_*.csv')):
        for row in c.read_csv(path):
            key=(int(row['case']),int(row['id']))
            if key in raw:raise RuntimeError('Duplicate old map outcome')
            raw[key]=int(row['status'])
    binary=np.fromfile(r.V3/'starts.bin').reshape(-1,4)[:1024]
    text=np.loadtxt(r.V3/'starts.csv',delimiter=',',skiprows=1)[:1024]
    # Keep the actual bit-level launch difference visible. A comparison of
    # these implementations remains paired by Sobol ID, but cannot isolate
    # the integrator/field change from the historical text/binary roundtrip.
    starts_equal=bool(np.array_equal(binary,text))
    data={};summary=[];ind=[];pairs=[];triggers=[]
    for case in cases:
        cfg=c.read_json(OUT/'rf'/case['case_id']/'config.json');values={i:r.outcome(case,i)['status'] for i in range(1024)};data[(case['node'],case['scheme'])]=values
        counts=Counter(values.values());oldcase=int(cfg['old_case']);ov={i:('retained' if raw[oldcase,i]==0 else 'escaped' if raw[oldcase,i]==1 else 'numerical_error') for i in range(1024)}
        effect,reps=paired(values,ov);shift=effect['delta_pp']
        summary.append(dict(case_id=case['case_id'],node=case['node'],scheme=case['scheme'],lambda_=cfg['lambda_'],Emax_eV=cfg['Emax_eV'],
            retained=counts['retained'],unknown=sum(v for k,v in counts.items() if k not in KNOWN),old_retained=int(old[oldcase]['retained']),
            net_change_pp=shift,CI95_low_pp=effect['CI95_low_pp'],CI95_high_pp=effect['CI95_high_pp'],discordant=effect['rescued']+effect['lost'],
            original_frozen_selection=case['node'] in {n['node'] for n in original},backend='full_complex_DOP853_dense',old_backend='projected_Yoshida64_endpoint'))
        ind.extend(dict(case_id=case['case_id'],id=i,replicate=i//256,status=values[i],old_status=ov[i]) for i in range(1024))
        if shift is None or abs(shift)>1:triggers.append(dict(node=case['node'],reason='net_shift_gt_1pp_or_unknown',scheme=case['scheme']))
    for node in sorted({x['node'] for x in cases}):
        effect,reps=paired(data[node,'R'],data[node,'S']);pairs.append(dict(node=node,**effect))
        row=next(x for x in summary if x['node']==node and x['scheme']=='R');other=next(x for x in summary if x['node']==node and x['scheme']=='S')
        olddelta=(row['old_retained']-other['old_retained'])*100/1024
        if effect['delta_pp'] is None or effect['delta_pp']*olddelta<0:triggers.append(dict(node=node,reason='changed_R_minus_S_sign_or_unknown',scheme='R-S'))
    allnodes={int(x['case']):x for x in c.read_csv(r.V3/'design.csv') if x['panel']=='map' and x['scheme']=='R'}
    present={x['node'] for x in cases};additional=[]
    # One prespecified ring of adjacent lambda nodes; the remaining map is
    # restricted if disagreement persists, rather than relabelled validated.
    for trigger in triggers:
        row=next(x for x in summary if x['node']==trigger['node']);energy=row['Emax_eV'];lam=row['lambda_']
        candidates=sorted([(i,float(x['lambda'])) for i,x in allnodes.items() if float(x['Emax_eV'])==energy],key=lambda x:x[1]);index=min(range(len(candidates)),key=lambda j:abs(candidates[j][1]-lam))
        for j in (index-1,index+1):
            if 0<=j<len(candidates):
                i,L=candidates[j];name=f'V3_{i}'
                if name not in present and name not in {a['node'] for a in additional}:additional.append(dict(node=name,case_R=i,case_S=i+1,lambda_=L,Emax_eV=energy,selection_reasons='adjacent_trigger'))
    decision=dict(triggered=bool(triggers),triggers=triggers,additional_nodes=additional if not (OUT/'registry_extension.json').exists() else [],
        extension_already_run=(OUT/'registry_extension.json').exists(),map_claim='Only individually checked nodes certified for the stated production field; complete legacy map remains exploratory supplementary context.',
        starts_binary_text_exact=starts_equal,starts_binary_text_changed_components=int(np.count_nonzero(binary!=text)),
        starts_binary_text_max_abs=float(np.max(abs(binary-text))),starts_bin_sha256=c.sha(r.V3/'starts.bin'),
        comparison_scope='Paired Sobol IDs, joint field/backend/event and archived binary/text start representation change; not an isolated integrator error estimate.')
    # These are regenerated when the one extension ring has completed.
    for name,value in [('map_summary.csv',summary),('map_paired_effects.csv',pairs),('map_individual_outcomes.csv',ind)]:
        path=OUT/'analysis'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(c.csv_data(value))
    c.atomic_json(OUT/'analysis/map_extension_decision.json',decision)
    print('MAP',len(pairs),'nodes; max net shift',max(abs(x['net_change_pp']) for x in summary if x['net_change_pp'] is not None),'pp; neighbours',len(decision['additional_nodes']),flush=True)
    return summary,pairs,decision


def hardware():
    cases=[x for reg in r.registries() for x in reg['cases'] if x['kind']=='hardware'];data={};summary=[];pairs=[]
    for case in cases:
        values={i:r.outcome(case,i)['status'] for i in range(1024)};data[case['scheme']]=values;counts=Counter(values.values())
        cfg=c.read_json(OUT/'rf'/case['case_id']/'config.json')
        summary.append(dict(scheme=case['scheme'],voltage_V=cfg['voltage_V'],coupling=cfg['coupling'],points=1024,retained=counts['retained'],unknown=sum(v for k,v in counts.items() if k not in KNOWN)))
    for x,y in [('R','S'),('R','D'),('S','D')]:
        effect,_=paired(data[x],data[y]);pairs.append(dict(contrast=x+'-'+y,**effect))
    write('hardware_250V.csv',summary);write('hardware_250V_paired.csv',pairs)
    print('HARDWARE',[(x['scheme'],x['retained']) for x in summary],flush=True)
    return summary,pairs


def indicator(row,N):
    event=row['escape_RF']
    if event is not None:return 'retained' if event>N else 'escaped'
    if row['reached_RF']>=N-1e-7:return 'retained'
    return 'unresolved'


def survival():
    folder=ROOT/'outputs/long_time_confinement/v1/matched_h50_cap16_N100000';cfg=c.read_json(folder/'config.json')
    cfghash=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
    starts=np.loadtxt(ROOT/'outputs/long_time_confinement/v1/source_archive/starts_p8.csv',delimiter=',',skiprows=1)
    if hashlib.sha256(starts.tobytes()).hexdigest()!=cfg['start_sha256']:raise RuntimeError('Long start hash differs')
    if cfg['dll_sha256']!=c.sha(ROOT/'outputs/article_control_study/v6/build/dop853_n48.dll') or cfg['source_sha256']!=c.sha(ROOT/'scripts/run_long_time_confinement.py'):raise RuntimeError('Long producer changed')
    fields=c.read_json(BASE/'fields/legacy_fields.json')
    for scheme in 'RSD':
        field=fields[f'P4_h50_{scheme}_full']
        if field['packed_complex_sha256']!=cfg['models'][scheme]['field_sha256']:raise RuntimeError('Long physical field differs')
    rows=[];inventory=[];individual=[];summary=[];events=[];late=[];checkpoints=[]
    for path in sorted((folder/'trajectories').glob('*.json')):
        row=c.read_json(path);rows.append(row);inventory.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=c.sha(path)))
        if row['config_hash']!=cfghash or row['replicate']!=row['id']//256:raise RuntimeError('Long outcome identity differs')
        history=row['history'];horizons=[x['horizon_RF'] for x in history]
        if horizons!=list(HORIZONS[:len(horizons)]):raise RuntimeError('Checkpoint sequence differs')
        if any(x['status']!='retained' for x in history[:-1]):raise RuntimeError('Escaped trajectory reinjected')
        if history[-1]['status']!=row['status'] or history[-1]['escape_RF']!=row['escape_RF']:raise RuntimeError('Terminal event/history differs')
        if row['status']=='escaped':
            if row['escape_RF'] is None or abs(np.linalg.norm(row['state'][:2])-1)>1e-7:raise RuntimeError('Invalid actual first exit')
            kind='first_exit'
        elif row['status']=='retained':
            if row['reached_RF']<100000-1e-7 or len(history)!=5:raise RuntimeError('Premature censor')
            kind='right_censored_at_horizon'
        else:kind='unresolved'
        individual.append(dict(scheme=row['scheme'],id=row['id'],replicate=row['replicate'],status=row['status'],observation=kind,first_exit_RF=row['escape_RF'],reached_RF=row['reached_RF'],source_sha256=inventory[-1]['sha256']))
        for item in history:
            N=item['horizon_RF'];expected=indicator(row,N)
            if expected!='unresolved' and item['status']!=expected:raise RuntimeError('Survival checkpoint mismatch')
            checkpoints.append(dict(scheme=row['scheme'],id=row['id'],horizon_RF=N,checkpoint_status=item['status'],event_reconstructed_status=expected))
    if len(rows)!=6144:raise RuntimeError('Long cohort size differs')
    for scheme in 'RSD':
        rr=[x for x in rows if x['scheme']==scheme]
        if sorted(x['id'] for x in rr)!=list(range(2048)):raise RuntimeError('Long ID population differs')
        times=sorted({0.,100000.,*[x['escape_RF'] for x in rr if x['escape_RF'] is not None]})
        for timepoint in times:
            values=[indicator(x,timepoint) for x in rr];unknown=values.count('unresolved');retained=values.count('retained')
            events.append(dict(scheme=scheme,time_RF=timepoint,retained=retained,unknown=unknown,survival_lower=retained/2048,survival_upper=(retained+unknown)/2048))
        for N in HORIZONS:
            values={x['id']:indicator(x,N) for x in rr};counts=Counter(values.values());effect,_=paired(values,{i:'escaped' for i in values},8)
            summary.append(dict(scheme=scheme,N_RF=N,n=2048,retained=counts['retained'],unknown=counts['unresolved'],fraction=counts['retained']/2048,
                CI95_low=effect['CI95_low_pp']/100 if effect['CI95_low_pp'] is not None else None,CI95_high=effect['CI95_high_pp']/100 if effect['CI95_high_pp'] is not None else None))
        early=np.array([sum(indicator(x,1000)=='retained' for x in rr if x['replicate']==k) for k in range(8)])
        end=np.array([sum(indicator(x,100000)=='retained' for x in rr if x['replicate']==k) for k in range(8)])
        if scheme in 'RS' and early.sum()!=dict(R=1775,S=467)[scheme]:raise RuntimeError('Prespecified late denominator differs')
        loss=early-end;loo=(loss.sum()-loss)/(early.sum()-early);se=float(np.sqrt(7/8*np.sum((loo-loo.mean())**2)));est=float(loss.sum()/early.sum());half=float(t.ppf(.975,7)*se)
        late.append(dict(scheme=scheme,denominator=int(early.sum()),late_losses=int(loss.sum()),conditional_loss=est,jackknife_se=se,CI95_low=max(0.,est-half),CI95_high=min(1.,est+half),scrambles=8))
    write('long_source_inventory.csv',inventory);write('survival_individual_outcomes.csv',individual);write('survival_checkpoints.csv',checkpoints)
    write('survival_steps.csv',events);write('survival_horizons.csv',summary);write('survival_late_losses.csv',late)
    write('survival_audit.json',dict(files=len(rows),actual_checkpoint_rows=len(checkpoints),all_checkpoint_matches=True,
        config_sha256=c.sha(folder/'config.json'),producer_sha256=cfg['source_sha256'],dll_sha256=cfg['dll_sha256'],
        right_censored=sum(x['observation']=='right_censored_at_horizon' for x in individual),unresolved=sum(x['observation']=='unresolved' for x in individual),
        claim='Finite-time survival of this frozen N48 model and lab cohort; no infinite-time trapping or universal individual-fate accuracy inferred.'))
    print('SURVIVAL',late,flush=True)
    return summary,late


def average():
    import run_remaining_average as a
    reg=c.read_json(a.OUT/'registry.json');summary=[];individual=[];controls=[]
    outcomes={g['name']:{i:c.read_json(a.OUT/'primary'/g['name']/f'outcomes/{i:04d}.json') for i in range(1024)} for g in reg['groups']}
    for label in reg['labels']:
        event='m3' if label['lab_event'] else 'centre';data=outcomes[label['group']];values={i:x[event+'_status'] for i,x in data.items()}
        rf={i:c.read_json(r.f.OLD/f"trajectories/{label['scheme']}_{label['variant']}_{i:04d}.json")['status'] for i in range(1024)}
        counts=Counter(values.values());effect,_=paired(values,rf);unknown=sum(v for k,v in counts.items() if k not in KNOWN)
        summary.append(dict(**label,points=1024,retained=counts['retained'],escaped=counts['escaped']+counts['initial_exit'],unknown=unknown,
            domain_unresolved=counts['domain_unresolved'],numerical_error=counts['numerical_error'],retention_lower=counts['retained']/1024,retention_upper=(counts['retained']+unknown)/1024,
            known_agreement=sum(values[i]==rf[i] for i in range(1024))/1024,**{k:v for k,v in effect.items() if k not in ('points',)}))
        individual.extend(dict(**label,id=i,replicate=i//256,status=values[i],RF_status=rf[i],first_exit_RF=data[i][event+'_exit_RF']) for i in range(1024))
    for group in reg['groups']:
        for event in ('centre','m3'):
            ref=outcomes[group['name']];new={i:c.read_json(a.OUT/'control'/group['name']/f'outcomes/{i:04d}.json') for i in range(256)}
            known=lambda x:x[event+'_status'] in KNOWN
            shifts=sum(new[i][event+'_status']=='retained' for i in new)-sum(ref[i][event+'_status']=='retained' for i in new)
            unknown_change=sum(known(ref[i])!=known(new[i]) or (not known(ref[i]) and ref[i][event+'_status']!=new[i][event+'_status']) for i in new)
            discordant=sum(ref[i][event+'_status']!=new[i][event+'_status'] for i in new)
            controls.append(dict(group=group['name'],event=event,points=256,net_retention_shift_pp=100*shifts/256,unknown_status_changes=unknown_change,discordant=discordant,
                extension_required=abs(100*shifts/256)>1 or unknown_change>0))
    write('M3_factorial_summary.csv',summary);write('M3_individual_outcomes.csv',individual);write('M3_numerical_controls.csv',controls)
    legacyfiles=[ROOT/'outputs/geometry_mechanism/geometry_mechanism_v2/average.py',r.V3/'M2_M3_vs_DOP853.csv']
    write('M3_inventory.json',dict(requested_labels=32,requested_outcomes=32768,unique_new_primary=reg['unique_integrations'],new_control=3072,
        reusable_legacy_production_combinations=0,reason='Legacy mode=2/3 ties position and velocity flags; projected real-mode fields, Verlet/Hermite sampled reconstruction and extended centre-domain policy differ from full-complex dense G protocol.',
        legacy_sources={x.relative_to(ROOT).as_posix():c.sha(x) for x in legacyfiles},
        largest_energy_error=max(x['max_energy_error'] for group in outcomes.values() for x in group.values() if 'max_energy_error' in x),
        extension_required=any(x['extension_required'] for x in controls),
        role='Diagnostic launch/event decomposition only; partial combinations are not independent physical launch protocols. Domain unknowns remain in all bounds.'))
    print('M3 full corrections',[(x['scheme'],x['variant'],x['retained'],x['unknown']) for x in summary if x['position_correction']==x['velocity_correction']==x['lab_event']==1],flush=True)
    print('M3 controls: extension',any(x['extension_required'] for x in controls),flush=True)
    return summary,controls


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--map',action='store_true');p.add_argument('--hardware',action='store_true');p.add_argument('--survival',action='store_true');p.add_argument('--average',action='store_true');args=p.parse_args()
    if args.map:map_analysis()
    if args.hardware:hardware()
    if args.survival:survival()
    if args.average:average()
