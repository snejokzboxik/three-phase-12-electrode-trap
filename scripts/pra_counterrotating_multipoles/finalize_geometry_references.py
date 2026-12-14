"""Canonical native/N48 comparison uses the original archived RF numbers.

Keep the SI-roundtrip reference as a separate rounding-sensitivity diagnostic.
No pre-existing trajectory, selection or native result is overwritten.
"""
from pathlib import Path
import numpy as np
import run_geometry_rf as r
c=r.c;e=r.e


def main():
    out=e.OUT/'native_analysis';rows=c.read_csv(out/'native_vs_N48.csv')
    starts=np.loadtxt(e.ROOT/'outputs/long_time_confinement/v1/source_archive/starts_p8.csv',delimiter=',',skiprows=1)
    corrected=[]
    for row in rows:
        value=dict(row,prior_N48_status=row['N48_status'],prior_N48_exit_RF=row['N48_exit_RF'],
                   canonical_reference='original archived dimensionless numbers, without inverse SI roundtrip')
        if int(row['id'])==2027:
            ref=c.read_json(e.OUT/f"unit_conversion_control/archive_exact_R2027_h{row['mesh_um']}.json")
            if not np.array_equal(ref['initial_state'],starts[2027]):raise RuntimeError('Exact archived start differs')
            value['N48_status']=ref['status'];value['N48_exit_RF']=ref['first_exit_RF']
            value['exit_difference_RF']=abs(float(row['native_exit_RF'])-ref['first_exit_RF']) if row['native_exit_RF'] and ref['first_exit_RF'] is not None else None
        value['status_disagreement']=value['native_status']!=value['N48_status'];corrected.append(value)
    (out/'native_vs_archive_exact_N48.csv').write_bytes(c.csv_data(corrected))
    unit=c.read_json(e.OUT/'unit_conversion_control/audit.json')
    c.atomic_json(out/'canonical_reference_audit.json',dict(status='COMPLETE_WITH_INDIVIDUAL_LIMITS',source_sha256=c.sha(Path(__file__)),
        canonical_native_N48_status_disagreements=sum(r['status_disagreement'] for r in corrected),
        exact_archive_additional_references=2,SI_roundtrip_additional_references=2,
        unit_roundtrip_sensitive_diagnostic_profiles=1 if unit['status']=='PROFILE_SENSITIVE_UNITS' else 0,
        max_unit_roundtrip_initial_error=unit['max_initial_roundtrip_error'],
        scope='R2027/h35 N48 fate changes with a one-ULP velocity roundtrip. Canonical archived numbers are used; ensemble 0..1023 is unchanged. No chaos or unique individual-fate claim.'))
    print(c.encode(c.read_json(out/'canonical_reference_audit.json')).decode())


if __name__=='__main__':main()
