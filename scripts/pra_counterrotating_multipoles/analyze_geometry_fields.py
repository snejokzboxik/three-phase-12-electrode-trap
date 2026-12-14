"""Stage E independent gradients, full minimax connectivity and field convergence."""
import heapq
import math
from pathlib import Path
import numpy as np
from scipy.ndimage import label
import build_geometry_fem as e
c=e.c
from acceptance_integral import standing_barrier
from three_phase_trap.rf_reconstruction import RFReconstruction
OUT=e.OUT/'field_analysis'


def minimax_grid(values):
    """Exact bottleneck on the polar 8-neighbour grid, including its seam.

    Binary search is over actual node values. Each sublevel is labelled by
    ndimage; union of periodic seam labels completes the cylinder topology.
    """
    values=np.asarray(values,float);levels=np.unique(values);nr,nt=values.shape
    def connected(threshold):
        labs,count=label(values<=threshold,structure=np.ones((3,3),int))
        if not labs[0,0]:return False
        parent=np.arange(count+1)
        def find(x):
            while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
            return x
        for offset in (-1,0,1):
            rr=np.arange(max(0,-offset),min(nr,nr-offset))
            for a,b in zip(labs[rr,0],labs[rr+offset,-1]):
                if a and b:parent[find(a)]=find(b)
        origin=find(labs[0,0])
        return any(v and find(v)==origin for v in np.unique(labs[-1]))
    lo,hi=-1,len(levels)-1
    while hi-lo>1:
        mid=(lo+hi)//2
        if connected(levels[mid]):hi=mid
        else:lo=mid
    return float(levels[hi])


def quadratures(rod,h,order=48,scheme='R'):
    q=RFReconstruction.load(e.folder(rod,h)/f'N{order}.json').unit_quadratures
    if scheme=='S':
        from three_phase_trap.rf_reconstruction import HarmonicQuadratures
        return HarmonicQuadratures(np.zeros_like(q.cosine),q.sine.copy(),q.reference_radius)
    return q


def voltage(rod):
    base=quadratures(1.5,50);q=quadratures(rod,50)
    return 250*abs(base.sine[4])/abs(q.sine[4])


def pseudo_grid(q,voltage,nr,nt):
    rho=np.linspace(0,1,nr+1);theta=np.arange(nt)*2*math.pi/nt
    z=rho[:,None]*np.exp(1j*theta[None,:])
    dc=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(q.cosine))
    ds=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(q.sine))
    protocol=c.read_json(e.BASE/'configs/protocol.json')
    factor=protocol['charge_C']**2*voltage**2/(4*protocol['mass_kg']*(2*math.pi*protocol['frequency_Hz'])**2*.008**2*1.602176634e-19)
    return factor*(abs(dc)**2+abs(ds)**2)


def rms(a,b):
    return float(np.sqrt(np.sum(abs(a-b)**2)/np.sum(abs(b)**2)))


def main():
    OUT.mkdir(parents=True,exist_ok=True);points=e.ring_points([.001,.004,.006,.0075,.0079,.008],513,.139)
    coeff=[];gradients=[];barriers=[]
    for rod in (.3,.6,1.5,1.9):
        for h in (50,35):
            print(f'field audit r={rod} h={h}',flush=True)
            native=e.SectorSampler(e.verified_sector(rod,h));H,dH=native.sample(points)
            actual=np.stack((-dH.imag,-dH.real),axis=-1)
            q=quadratures(rod,h);q96=quadratures(rod,h,96)
            qcoarse=quadratures(rod,50)
            f=np.stack(q.field_quadratures(points),axis=-1);f96=np.stack(q96.field_quadratures(points),axis=-1)
            f50=np.stack(qcoarse.field_quadratures(points),axis=-1)
            c4=abs(q.sine[4]);c8=abs(q.sine[8]);leading=abs(q.cosine[4])**2+abs(q.sine[4])**2
            coeff.append(dict(rod_radius_mm=rod,mesh_um=h,c4_abs=c4,c8_abs=c8,beta_abs=2*c8/c4,
                c4_change_from_h50=abs(c4/abs(qcoarse.sine[4])-1),
                c8_change_from_h50=abs(c8/abs(qcoarse.sine[8])-1),
                UR_V=voltage(rod),US_V=math.sqrt(2)*voltage(rod),
                leading_R_to_S_norm_ratio=math.sqrt(leading/abs(q.sine[4])**2),
                c4_real=float(q.sine[4].real),c4_imag=float(q.sine[4].imag),
                c8_real=float(q.sine[8].real),c8_imag=float(q.sine[8].imag)))
            for j,radius in enumerate([.001,.004,.006,.0075,.0079,.008]):
                sl=slice(513*j,513*(j+1))
                gradients.append(dict(rod_radius_mm=rod,mesh_um=h,radius_m=radius,
                    native_N48_relative_rms=rms(f[sl],actual[sl]),
                    N96_N48_relative_rms=rms(f96[sl],f[sl]),
                    h35_h50_relative_rms=rms(f[sl],f50[sl]),
                    native_N48_max_absolute_unit_V_m=float(abs(f[sl]-actual[sl]).max())))
            # Same voltages on both meshes; no mesh-error compensation.
            for scheme in 'RS':
                qq=quadratures(rod,h,48,scheme);U=voltage(rod)*(math.sqrt(2) if scheme=='S' else 1)
                previous=None
                for nr,nt in [(192,720),(384,1440)]:
                    grid=pseudo_grid(qq,U,nr,nt);barrier=minimax_grid(grid)
                    ray=float(np.min(np.max(grid,axis=0)))
                    barriers.append(dict(rod_radius_mm=rod,mesh_um=h,scheme=scheme,order=48,nr=nr,ntheta=nt,voltage_V=U,
                        minimax_eV=barrier,barrier_above_origin_eV=barrier-float(grid[0,0]),
                        radial_ray_minmax_eV=ray,connectivity_refinement_relative=abs(barrier/previous-1) if previous else None))
                    previous=barrier
                if h==35:
                    grid96=pseudo_grid(quadratures(rod,h,96,scheme),U,384,1440)
                    barriers.append(dict(rod_radius_mm=rod,mesh_um=h,scheme=scheme,order=96,nr=384,ntheta=1440,voltage_V=U,
                        minimax_eV=minimax_grid(grid96),barrier_above_origin_eV=minimax_grid(grid96)-float(grid96[0,0]),
                        radial_ray_minmax_eV=float(np.min(np.max(grid96,axis=0))),connectivity_refinement_relative=None))
    for name,rows in [('coefficients',coeff),('gradient_controls',gradients),('minimax',barriers)]:
        (OUT/f'{name}.csv').write_bytes(c.csv_data(rows))
    controls=[]
    for rod in (.3,.6,1.5,1.9):
        for scheme in 'RS':
            pair=[next(r for r in barriers if r['rod_radius_mm']==rod and r['scheme']==scheme and r['mesh_um']==h and r['order']==48 and r['nr']==384) for h in (50,35)]
            cutoff=next(r for r in barriers if r['rod_radius_mm']==rod and r['scheme']==scheme and r['mesh_um']==35 and r['order']==96)
            controls.append(dict(rod_radius_mm=rod,scheme=scheme,minimax_h50_eV=pair[0]['minimax_eV'],minimax_h35_eV=pair[1]['minimax_eV'],
                mesh_relative=abs(pair[1]['minimax_eV']/pair[0]['minimax_eV']-1),
                cutoff_relative=abs(cutoff['minimax_eV']/pair[1]['minimax_eV']-1),
                connectivity_refinement_relative=max(r['connectivity_refinement_relative'] for r in pair)))
    (OUT/'barrier_controls.csv').write_bytes(c.csv_data(controls))
    audit=dict(status='PASS' if max(r['c4_change_from_h50'] for r in coeff)<=.01 and max(r['c8_change_from_h50'] for r in coeff)<=.01
        and all(r['mesh_relative']<=.03 and r['cutoff_relative']<=.03 and r['connectivity_refinement_relative']<=.03 for r in controls) else 'REVIEW_REQUIRED',
        max_c4_mesh_relative=max(r['c4_change_from_h50'] for r in coeff),max_c8_mesh_relative=max(r['c8_change_from_h50'] for r in coeff),
        max_barrier_mesh_relative=max(r['mesh_relative'] for r in controls),max_barrier_cutoff_relative=max(r['cutoff_relative'] for r in controls),
        max_connectivity_refinement_relative=max(r['connectivity_refinement_relative'] for r in controls),
        coefficient_target=.01,barrier_target=.03,source_sha256=c.sha(Path(__file__)))
    c.atomic_json(OUT/'audit.json',audit);print(c.encode(audit).decode(),flush=True)


if __name__=='__main__':main()
