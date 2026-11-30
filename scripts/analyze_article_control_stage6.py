"""Audit and paired replica statistics for the fixed stage-6 panels."""
from pathlib import Path
import sys,json,csv,math,argparse,itertools
from collections import Counter,defaultdict
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from three_phase_trap.long_rf_run import sha,write_json
OUT=ROOT/'outputs/article_control_study/v6'

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def interval(values,limits):
    values=np.asarray(values,float)
    if len(values)<2 or not np.all(np.isfinite(values)):raise ValueError('Need independent finite replica means')
    mean=float(values.mean());se=float(values.std(ddof=1)/np.sqrt(len(values)));half=float(t.ppf(.975,len(values)-1)*se)
    return dict(mean=mean,se=se,half_width=half,ci95=[max(limits[0],mean-half),min(limits[1],mean+half)],replicate_means=values.tolist())

def binary(rows):
    output={}
    for row in rows:
        if not row['complete'] or row['status'] not in ('retained','escaped'):raise ValueError('Unresolved outcome')
        sid=row['sample_id']
        if sid in output:raise ValueError('Duplicate sample')
        output[sid]=float(row['status']=='retained')
    return output

def summarize(rows):
    data=binary(rows);by_rep=defaultdict(list)
    for sid,value in data.items():by_rep[sid.split('_')[0]].append(value)
    assert len(set(map(len,by_rep.values())))==1
    return dict(n=len(data),retained=int(sum(data.values())),replicates=len(by_rep),**interval([np.mean(by_rep[k]) for k in sorted(by_rep)],(0,1)))

def paired(left,right):
    a,b=binary(left),binary(right)
    if set(a)!=set(b):raise ValueError('Pair IDs differ')
    by_rep=defaultdict(list)
    for sid in sorted(a):by_rep[sid.split('_')[0]].append(a[sid]-b[sid])
    return dict(n_pairs=len(a),discordant=sum(a[s]!=b[s] for s in a),**interval([np.mean(by_rep[k]) for k in sorted(by_rep)],(-1,1)))

def csv_write(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as stream:
        w=csv.DictWriter(stream,fieldnames=keys);w.writeheader()
        w.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--tables-only',action='store_true');args=p.parse_args()
    protocol=read(OUT/'protocol.json');completion=read(OUT/'completion.json')
    assert completion['protocol_sha256']==sha(OUT/'protocol.json') and not completion['unresolved']
    records=[]
    for case in protocol['cases']:
        path=OUT/'checkpoints'/f"{case['case_id']}.json"
        assert sha(path)==completion['checkpoints_sha256'][case['case_id']]
        row=read(path);assert row['case_id']==case['case_id'] and row['physics_hash']==case['physics_hash']
        assert row['complete'] and row['status'] in ('retained','escaped')
        assert np.all(np.isfinite(row['state_dimensionless']))
        if row['status']=='retained':assert row['reached_RF']==case['horizon'] and row['escape_RF'] is None
        else:assert 0<=row['escape_RF']<=case['horizon']
        records.append(row)
    assert len(records)==len(protocol['cases'])==14208
    group=defaultdict(list)
    for row in records:group[(row['panel'],row['kind'])].append(row)
    primary={k:group['primary',k] for k in ('A','B','C')}
    for kind,rows in primary.items():
        group['phase0_subset',kind]=[r for r in rows if int(r['sample_id'][1:3])<4 and int(r['sample_id'].split('_')[1])<64]
        group['reference4mm_subset',kind]=group['phase0_subset',kind]
        group['primary_first4',kind]=[r for r in rows if int(r['sample_id'][1:3])<4]
        ids={r['sample_id'] for r in group['long3000',kind]}
        group['long1000_same_subset',kind]=[r for r in rows if r['sample_id'] in ids]
    estimates=[];pairs=[];sensitivity=[];ablations=[];normalization=[]
    factor=math.pi**2*.0075**2*(2*5*1.602176634e-19/(100000*1.6605390666e-27))
    for (panel,kind),rows in sorted(group.items()):
        result=summarize(rows);result.update(panel=panel,kind=kind,A4_mean=factor*result['mean'],A4_ci95=[factor*x for x in result['ci95']])
        estimates.append(result)
    for panel in sorted({p for p,k in group}):
        kinds=sorted(k for p,k in group if p==panel)
        for left,right in itertools.combinations(kinds,2):
            pairs.append(dict(panel=panel,left=left,right=right,**paired(group[panel,left],group[panel,right])))
    for panel in ('mesh35','step128','long3000','phase90','phase180','phase270','reference2mm','reference6mm'):
        for kind in ('A','B','C'):
            ids={r['sample_id'] for r in group[panel,kind]}
            reference=[r for r in primary[kind] if r['sample_id'] in ids]
            comparison=paired(group[panel,kind],reference)
            sensitivity.append(dict(panel=panel,kind=kind,definition='panel minus primary on identical subset',**comparison))
    for kind in ('A','B','C'):
        ablations.append(dict(kind=kind,definition='full N48 minus leading mode on first four scrambles',**paired(group['primary_first4',kind],group['ideal','ideal'+kind])))
    baseline=ROOT/'outputs/octupole_comparison_home/dimensionless_acceptance_v12/results/baseline_equal_250V_phase0_N1000/trajectory_results.csv'
    with baseline.open() as stream:equal=list(csv.DictReader(stream))
    for kind in ('A','B','C'):
        old=[dict(r,complete=True) for r in equal if r['model']==f'{kind}_h50_scale1']
        normalization.append(dict(kind=kind,equal=summarize(old),matched_first4=summarize(group['primary_first4',kind]),
                                  matched_minus_equal=paired(group['primary_first4',kind],old)))
    for name,rows in [('estimates',estimates),('paired_contrasts',pairs),('numerical_sensitivity',sensitivity),('harmonic_ablations',ablations)]:csv_write(OUT/f'{name}.csv',rows)
    precision={r['left']+'-'+r['right']:r['half_width']<=.05 for r in pairs if r['panel']=='primary' and r['left']=='A'}
    provenance=Counter(r.get('origin') for r in records)
    result=dict(complete_records=len(records),unique_physics=len({c['physics_hash'] for c in protocol['cases']}),
                provenance=dict(provenance),hidden_exits=sum(bool(r.get('hidden_exit')) for r in records),
                physical_domain_A4=factor,estimates=estimates,pairs=pairs,sensitivity=sensitivity,ablations=ablations,
                equal_matched=normalization,primary_precision_pass=precision,protocol_sha256=sha(OUT/'protocol.json'),
                completion_sha256=sha(OUT/'completion.json'))
    if not args.tables_only:
        scipy=read(OUT/'scipy_controls/summary.json');native=read(OUT/'native_controls_corrected/summary.json')
        assert scipy['passed'] and native['complete']==12
        comparisons=[]
        for row in native['results']:
            kind=row['model'];sid=row['reason'];mesh=row['mesh_um']
            # Same voltage as primary, including for mesh35; no renormalization here.
            spec=next(s for s in protocol['specs'].values() if s['kind']==kind and s['mesh_um']==mesh and s['phase_deg']==0 and s['comparison_radius_m']==.004)
            from dataclasses import replace
            import run_acceptance_v12 as v12
            from three_phase_trap.compiled_acceptance import compiled_segment
            v12._init_worker([spec],{});model=v12._WORKER_MODELS[spec['name']][0]
            model=replace(model,coupling=model.coupling*row['voltage_V']/spec['voltage_V'])
            identity=dict(spec=spec,voltage_V=row['voltage_V'],sample_id=sid,initial=protocol['samples'][sid],build=protocol['build'])
            import hashlib
            identity_hash=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
            folder=OUT/'N48_native_references';folder.mkdir(exist_ok=True)
            path=folder/f'{kind}_h{mesh}_{sid}.json'
            if path.exists():
                cached=read(path);assert cached['identity_hash']==identity_hash
                y=np.array(cached['state']);start=cached['reached_RF'];rf_status=cached['status']
            else:
                y=np.array(protocol['samples'][sid]);start=0.
                for end in [250,500,750,1000]:
                    rf,diag=compiled_segment(model,y,start,end);y=rf.final_state;start=rf.reached_period
                    if rf.status!='retained':break
                rf_status=rf.status
                write_json(path,dict(identity_hash=identity_hash,status=rf_status,state=y.tolist(),reached_RF=start))
            unit=np.array([.008,.008,.008*2*np.pi*100000,.008*2*np.pi*100000])
            error=float(np.max(np.abs(np.array(row['final_state_SI'])/unit-y)))
            comparisons.append(dict(kind=kind,mesh_um=mesh,sample_id=sid,native_status=row['status'],N48_status=rf_status,
                        classification_agrees=row['status']==rf_status,native_reached_RF=row['reached_RF'],N48_reached_RF=start,
                        clock_error_RF=abs(row['reached_RF']-start),state_dimensionless_error=error,
                        native_N48_ring_relative_rms=row['native_N48_ring_relative_rms']))
        csv_write(OUT/'native_comparisons.csv',comparisons)
        result['scipy_controls']=scipy
        result['native_controls']=dict(comparisons=comparisons,classification_agrees=sum(c['classification_agrees'] for c in comparisons),
                checked_steps=sum(r['checked_steps'] for r in native['results']),crossings=sum(r['crossings'] for r in native['results']),
                max_zero_time_run=max(r['max_zero_time_run'] for r in native['results']))
    write_json(OUT/'analysis.json',result)
    print(json.dumps(dict(primary=[r for r in estimates if r['panel']=='primary'],primary_contrasts=[r for r in pairs if r['panel']=='primary'],
                         sensitivity=sensitivity,precision=precision),indent=2),flush=True)

if __name__=='__main__':main()
