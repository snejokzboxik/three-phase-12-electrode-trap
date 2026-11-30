"""Independent force, analytic flight, SciPy trajectory and archive checks."""
from pathlib import Path
import sys,json,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import run_acceptance_v12 as v12
from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel,integrate_segment
from three_phase_trap.compiled_acceptance import compiled_segment,compiled_rhs

def main():
    folder=ROOT/'outputs/article_control_study/v6'
    if (folder/'protocol.json').exists():
        report=json.loads((folder/'backend_validation.json').read_text())
        assert report['passed'] and report['build_sha256']==v12._sha(folder/'build/build.json')
        print('Frozen pre-production validation preserved; use pytest for fresh independent checks.',flush=True)
        return
    specs,_=v12._make_model_specs(['A','B','C'],[50],[1.0],'matched',4,0)
    v12._init_worker(specs,{})
    rng=np.random.default_rng(9326);force_error=0.;checks=[]
    for model,_ in v12._WORKER_MODELS.values():
        for _ in range(200):
            y=rng.uniform(-1,1,4);t=rng.uniform(0,100000)
            expected=model.rhs(t,y);actual=compiled_rhs(model,y,t)
            force_error=max(force_error,float(np.max(np.abs(actual-expected))))
            np.testing.assert_allclose(actual,expected,rtol=2e-12,atol=2e-12)
    free=DimensionlessRFModel(np.zeros(2,complex),np.zeros(2,complex),0)
    flight,_=compiled_segment(free,[0,0,.1,0],0,10)
    assert flight.status=='escaped' and abs(flight.escape_period-10/(2*np.pi))<1e-12
    states,_=v12._generate_samples(0,8,121112,0,.0075,5)
    for name,(model,_) in v12._WORKER_MODELS.items():
        for i in range(4):
            began=time.perf_counter();cpp,diag=compiled_segment(model,states[i],0,20)
            elapsed=time.perf_counter()-began
            scipy=integrate_segment(model,states[i],0,20,samples_per_rf=4)
            error=float(np.max(np.abs(cpp.final_state-scipy.final_state)))
            assert cpp.status==scipy.status
            assert abs(cpp.reached_period-scipy.reached_period)<1e-7
            assert error<2e-8,(name,i,error)
            checks.append(dict(model=name,index=i,horizon=20,status=cpp.status,state_error=error,wall_s=elapsed,**diag))
    old=ROOT/'outputs/octupole_comparison_home/dimensionless_acceptance_v12/runs/553b80612e379086a46e_matched_ref4mm_phase0_4x256'
    for path in sorted((old/'checkpoints').rglob('*.json')):
        row=json.loads(path.read_text());model=v12._WORKER_MODELS[row['model']][0]
        i=int(row['sample_id'].split('_')[1]);y=states[i].copy();reached=0.;began=time.perf_counter()
        for end in [250,500,750,1000]:
            result,diag=compiled_segment(model,y,reached,end);y=result.final_state;reached=result.reached_period
            if result.status!='retained':break
        error=float(np.max(np.abs(y-np.array(row['state_dimensionless']))))
        assert result.status==row['status']
        assert abs(reached-row['reached_RF'])<1e-6
        assert error<2e-7,(row['model'],i,error)
        checks.append(dict(model=row['model'],index=i,horizon=1000,status=result.status,state_error=error,
                           wall_s=time.perf_counter()-began,archive_sha256=v12._sha(path),**diag))
        print(json.dumps(checks[-1]),flush=True)
    report=dict(passed=True,force_checks=600,max_force_absolute_error=force_error,analytic_free_flight=True,checks=checks,
                build_sha256=v12._sha(ROOT/'outputs/article_control_study/v6/build/build.json'))
    (ROOT/'outputs/article_control_study/v6/backend_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='checks'}),flush=True)

if __name__=='__main__':main()
