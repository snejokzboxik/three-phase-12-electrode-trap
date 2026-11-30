"""Performance pilot for audited full-spectrum DOP853; no historical edits."""
from pathlib import Path
import json,sys,time,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'src'))
import run_acceptance_v12 as old
from three_phase_trap.compiled_acceptance import compiled_segment
OUT=ROOT/'outputs/long_time_confinement/v1'

def main():
    specs,_=old._make_model_specs(['A','B','C'],[50],[1.],'matched',4,0)
    old._init_worker(specs,{})
    starts=np.loadtxt(OUT/'source_archive/starts_p8.csv',delimiter=',',skiprows=1)
    results=[]
    for scheme,kind in zip('RSD','ABC'):
        rows=list(csv.DictReader((OUT/'source_archive/matched_simd_s32_n2048_N100000.csv').open()))
        cohort=[r for r in rows if r['scheme']==scheme]
        survivor=min(int(r['id']) for r in cohort if int(r['status'])==0)
        late=min((r for r in cohort if 1000<float(r['exit_rf'])<30000),key=lambda r:float(r['exit_rf']))
        model=next(m for m,s in old._WORKER_MODELS.values() if s['kind']==kind)
        for role,i,cap,horizon in [('survivor',survivor,1/16,10000),('survivor',survivor,1/32,1000),('late',int(late['id']),1/16,1000)]:
            began=time.perf_counter();answer,stats=compiled_segment(model,starts[i],0,horizon,max_step_rf=cap,samples_per_rf=1)
            record=dict(scheme=scheme,id=i,role=role,horizon_RF=horizon,max_step_rf=cap,status=answer.status,
                reached_RF=answer.reached_period,escape_RF=answer.escape_period,seconds=time.perf_counter()-began,**stats)
            results.append(record);print(json.dumps(record),flush=True)
    (OUT/'performance_pilot_adaptive.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':main()
