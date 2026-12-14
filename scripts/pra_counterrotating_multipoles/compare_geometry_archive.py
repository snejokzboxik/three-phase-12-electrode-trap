"""Keep old MFS RF distinct; compare barriers again on the same polar grid."""
from pathlib import Path
import math
import numpy as np
import analyze_geometry_fields as f
import build_geometry_fem as e
c=e.c
from three_phase_trap.rf_reconstruction import HarmonicQuadratures
OUT=e.OUT/'archive_comparison'
OLD=e.ROOT/'outputs/geometry_mechanism/geometry_mechanism_v2'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    radii=np.load(OLD/'radii.npy');fields=np.load(OLD/'fields.npy')
    archive=c.read_csv(OLD/'geometry_summary.csv');fem=c.read_csv(e.OUT/'field_analysis/coefficients.csv')
    barriers=c.read_csv(e.OUT/'field_analysis/barrier_controls.csv');rows=[]
    for rod in (.3,.6,1.5,1.9):
        idx=int(np.argmin(abs(radii-rod)))
        if abs(radii[idx]-rod)>1e-8:raise RuntimeError('Missing MFS comparison radius')
        modes=fields[idx];legacy=next(r for r in archive if abs(float(r['rod_mm'])-rod)<1e-8)
        measured=next(r for r in fem if float(r['rod_radius_mm'])==rod and int(r['mesh_um'])==35)
        for scheme in 'RS':
            q=HarmonicQuadratures(modes[1,:49].copy() if scheme=='R' else np.zeros(49,complex),modes[0,:49].copy(),.008)
            U=250*abs(f.quadratures(1.5,50).sine[4])/abs(q.sine[4])*(math.sqrt(2) if scheme=='S' else 1)
            grid=f.pseudo_grid(q,U,384,1440);barrier=f.minimax_grid(grid)
            fb=next(r for r in barriers if float(r['rod_radius_mm'])==rod and r['scheme']==scheme)
            rows.append(dict(rod_radius_mm=rod,scheme=scheme,MFS_c4_abs=float(abs(modes[0,4])),MFS_c8_abs=float(abs(modes[0,8])),
                FEM_h35_c4_abs=float(measured['c4_abs']),FEM_h35_c8_abs=float(measured['c8_abs']),
                c4_relative_FEM_minus_MFS=float(measured['c4_abs'])/abs(modes[0,4])-1,
                c8_relative_FEM_minus_MFS=float(measured['c8_abs'])/abs(modes[0,8])-1,
                MFS_same_polar_minimax_eV=barrier,FEM_h35_polar_minimax_eV=float(fb['minimax_h35_eV']),
                same_grid_barrier_relative=float(fb['minimax_h35_eV'])/barrier-1,
                archival_cartesian401_barrier_eV=float(legacy[f'full_grid401_barrier_eV_{scheme}']),
                archival_projected_Yoshida_retained=int(float(legacy[f'rf_retained_{scheme}'])),
                archival_RF_scope='MFS projected harmonic field, Yoshida endpoints; distinct from new full-complex FEM/DOP853',
                matched_voltage_for_comparison_V=U))
    (OUT/'MFS_FEM.csv').write_bytes(c.csv_data(rows))
    c.atomic_json(OUT/'audit.json',dict(status='PASS' if all(abs(r['c4_relative_FEM_minus_MFS'])<.01 and abs(r['c8_relative_FEM_minus_MFS'])<.01 and abs(r['same_grid_barrier_relative'])<.03 for r in rows) else 'REVIEW_REQUIRED',
        sampled_radii_mm=[.3,.6,1.5,1.9],all_archival_MFS_radii_mm=radii.tolist(),
        source_sha256=c.sha(Path(__file__)),input_sha256={p.name:c.sha(p) for p in (OLD/'radii.npy',OLD/'fields.npy',OLD/'geometry_summary.csv')},
        scope='independent MFS field comparison at four FEM-validated radii; other thirteen remain MFS only'))
    print('MFS same-grid field/barrier comparison saved',flush=True)


if __name__=='__main__':main()
