"""Check SI/dimensionless roundoff for the disputed archive ID explicitly."""
from pathlib import Path
import math
import numpy as np
import run_geometry_rf as r
c=r.c;e=r.e
OUT=e.OUT/'unit_conversion_control'


def main():
    native=c.read_json(e.OUT/'native/registry.json');omega=2*math.pi*native['protocol']['frequency_Hz']
    starts=np.loadtxt(e.ROOT/'outputs/long_time_confinement/v1/source_archive/starts_p8.csv',delimiter=',',skiprows=1)
    scales=np.array([.008,.008,.008*omega,.008*omega]);rows=[];c.library()
    for h in (50,35):
        job=next(j for j in native['jobs'] if j['physical']['id']==2027 and j['physical']['mesh_um']==h)
        original=starts[2027];roundtrip=np.array(job['physical']['initial_state_SI'])/scales
        m,_=r.model(1.5,h,'R');path=OUT/f'archive_exact_R2027_h{h}.json'
        if path.exists():result=c.read_json(path)
        else:
            value,stats=c.compiled_segment(m,original,0.,1000.,max_step_rf=1/16,rtol=2e-10,atol=2e-12,samples_per_rf=1)
            result=dict(status=value.status,first_exit_RF=value.escape_period,reached_RF=value.reached_period,
                        final_state=value.final_state.tolist(),initial_state=original.tolist(),source_sha256=c.sha(Path(__file__)))
            c.atomic_json(path,result)
        old=c.read_json(e.OUT/f'native_analysis/additional_N48/R_2027_h{h}.json')
        rows.append(dict(mesh_um=h,id=2027,scheme='R',max_initial_unit_roundtrip_error=float(abs(original-roundtrip).max()),
            exact_archive_status=result['status'],SI_roundtrip_reference_status=old['status'],
            exact_archive_exit_RF=result['first_exit_RF'],SI_roundtrip_reference_exit_RF=old['first_exit_RF'],
            status_disagreement=result['status']!=old['status'],
            exit_difference_RF=abs(result['first_exit_RF']-old['first_exit_RF']) if result['first_exit_RF'] is not None and old['first_exit_RF'] is not None else None))
    (OUT/'comparisons.csv').write_bytes(c.csv_data(rows))
    c.atomic_json(OUT/'audit.json',dict(status='PASS' if not any(r['status_disagreement'] for r in rows) else 'PROFILE_SENSITIVE_UNITS',
        additional_exact_archive_RF=2,max_initial_roundtrip_error=max(r['max_initial_unit_roundtrip_error'] for r in rows),
        max_exit_difference_RF=max(r['exit_difference_RF'] or 0. for r in rows),
        interpretation='Original SI-reference comparisons preserved; exact archived dimensionless starts checked separately. No equivalence of individual native and N48 fates follows.',source_sha256=c.sha(Path(__file__))))
    print(c.encode(c.read_json(OUT/'audit.json')).decode())


if __name__=='__main__':main()
