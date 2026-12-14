"""Prespecified extreme-radius cutoff and step controls on full common starts."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import hashlib
import time
import numpy as np
import run_geometry_rf as r
c=r.c;e=r.e
OUT=e.OUT/'RF_controls'


def main():
    cases=[x for x in r.load()['cases'] if x['rod_radius_mm'] in (.3,1.9) and x['mesh_um']==35]
    design=dict(selected_radii_mm=[.3,1.9],mesh_um=35,profiles=['N48_cap64','N96_cap16'],points_per_profile=4096,
                selection='extreme radii, both schemes, all four original scrambles; chosen before RF comparison analysis',source_sha256=c.sha(Path(__file__)))
    e.frozen(OUT/'design.json',design);c.library();jobs=[]
    for case in cases:
        base=r.OUT/f"cases/{case['case_id']}";original=c.read_json(base/'config.json');starts=c.read_csv(base/'starts.csv')
        for profile,order,cap in [('N48_cap64',48,64),('N96_cap16',96,16)]:
            m,_=r.model(case['rod_radius_mm'],35,case['scheme'],order)
            # Independently check the variable-order compiled Horner force.
            from three_phase_trap.compiled_acceptance import compiled_rhs
            force_error=0.
            for phase in (.13,1.2,3.8):
                state=np.array([.78,.52,.001,-.002])
                force_error=max(force_error,float(np.max(abs(compiled_rhs(m,state,phase)[2:]-m.acceleration(state[:2],phase)))))
            if force_error>1e-12:raise RuntimeError('Compiled N96 force disagrees with Python')
            cfg=dict(original,order=order,max_step_RF=1/cap,field_sha256=hashlib.sha256(c.packed(m).tobytes()).hexdigest(),
                field_source_sha256=c.sha(e.folder(case['rod_radius_mm'],35)/f'N{order}.json'),control_profile=profile,
                control_source_sha256=c.sha(Path(__file__)),compiled_force_max_error=force_error)
            folder=OUT/profile/case['case_id'];e.frozen(folder/'config.json',cfg)
            for start in starts:
                if not c.terminal(folder/f"outcomes/{int(start['id']):04d}.json",1000.):jobs.append((folder,case['case_id'],cfg,m,start))
    began=time.perf_counter();cpu=time.process_time()
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(c.run_job,*j) for j in jobs]
        for count,future in enumerate(as_completed(futures),1):
            future.result()
            if count%512==0 or count==len(jobs):
                progress=dict(finished_new=count,scheduled=len(jobs),wall_seconds=time.perf_counter()-began)
                c.atomic_json(OUT/'progress.json',progress);print(c.encode(progress).decode(),flush=True)
    c.atomic_json(OUT/'execution.json',dict(new_jobs=len(jobs),wall_seconds=time.perf_counter()-began,CPU_seconds=time.process_time()-cpu,workers=4))


if __name__=='__main__':main()
