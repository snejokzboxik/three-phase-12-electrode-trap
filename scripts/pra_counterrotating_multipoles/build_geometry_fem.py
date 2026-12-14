"""Stage E: radius-keyed P4 FEM fields; immutable historical caches are read-only."""
import os
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name]='1'
import argparse
import ast
from dataclasses import replace
import math
from pathlib import Path
import sys
import time
import numpy as np
import run_pilot as c
ROOT,BASE=c.ROOT,c.BASE
OUT=BASE/'geometry_fem'
from three_phase_trap.config import ProjectConfig,GeometryConfig,MeshConfig
from three_phase_trap.gmsh_mesh import generate_mesh_artifacts
from three_phase_trap.direct_fem import SectorSolution,solve_sector,RHO,vandermonde
from three_phase_trap.rf_reconstruction import RFReconstruction,fit_harmonic_quadratures
import matplotlib.tri as mtri


def frozen(path,value):
    data=c.encode(value)
    if path.exists():
        if path.read_bytes()!=data:raise RuntimeError(f'Frozen E artifact changed: {path}')
    else:c.atomic_json(path,value)


def folder(rod,h):
    return OUT/f'fields/r{str(float(rod)).replace(".","p")}/h{h}'


def assets(rod,h):
    if rod==1.5:
        return (ROOT/f'outputs/meshes/gmsh_{h}um/trap.msh',
                ROOT/f'outputs/abc_validation/direct_fem_validation/v2/h{h}_P4/sector_solution.npz')
    directory=folder(rod,h)
    return directory/'mesh/trap.msh',directory/'sector_solution.npz'


def verified_sector(rod,h):
    mesh,solution=assets(rod,h)
    if rod==1.5:
        meta=c.read_json(solution.parent/'complete.json');sig=meta['signature']
        for path,expected in [(mesh,sig['full_mesh_sha256']),(mesh.with_name('sector.msh'),sig['sector_mesh_sha256']),
                              (solution,meta['artifacts'][solution.name]),(solution.parent/'direct_fem_source.py',sig['direct_module_sha256'])]:
            if c.sha(path)!=expected:raise RuntimeError('Baseline FEM signature changed')
        # The current module added a different cyclic character for another
        # model. Authenticate the archived producer and require the complete
        # sector solve implementation to remain syntactically identical.
        def functions(path):
            tree=ast.parse(path.read_text(encoding='utf-8'))
            return {node.name:ast.dump(node,include_attributes=False) for node in tree.body if isinstance(node,ast.FunctionDef)}
        old=functions(solution.parent/'direct_fem_source.py');current=functions(ROOT/'src/three_phase_trap/direct_fem.py')
        for name in ('exponents','vandermonde','sector_mesh','cyclic_reduction','canonical_nodal_values','solve_sector'):
            if old[name]!=current[name]:raise RuntimeError(f'Baseline sector solve implementation changed: {name}')
        geom=c.read_json(mesh.with_suffix('.json'))['geometry']
        if geom['electrode_radius']!=.0015:raise RuntimeError('Baseline radius differs')
    else:
        meta=c.read_json(folder(rod,h)/'solve.json')
        if c.sha(solution)!=meta['sector_sha256'] or c.sha(mesh)!=meta['full_mesh_sha256']:
            raise RuntimeError('New FEM cache checksum mismatch')
    return SectorSolution.load(solution)


class SectorSampler:
    """Native P4 value/gradient on sector, with the exact cyclic character.

    Used for field extraction, never for a smoothed native trajectory force.
    """
    def __init__(self,sector):
        self.sector=sector
        v=sector.points[sector.triangles];self.origin=v[:,0]
        self.inverse=np.linalg.inv(np.swapaxes(v[:,1:]-v[:,[0]],1,2))
        self.finder=mtri.Triangulation(*sector.points.T,sector.triangles).get_trifinder()

    def sample(self,points):
        xy=np.asarray(points);flat=xy.reshape(-1,2)
        phi=np.arctan2(flat[:,1],flat[:,0]);k=np.floor((phi+math.pi/12)/(math.pi/6)).astype(int)
        angle=k*math.pi/6;co,si=np.cos(angle),np.sin(angle)
        local=np.column_stack((co*flat[:,0]+si*flat[:,1],-si*flat[:,0]+co*flat[:,1]))
        ids=self.finder(*local.T)
        if np.any(ids<0):raise ValueError('FEM query outside sector vacuum')
        uv=np.einsum('nij,nj->ni',self.inverse[ids],local-self.origin[ids])
        coeff=self.sector.coefficients[ids]
        values=np.sum(coeff*vandermonde(uv,self.sector.degree),axis=1)*RHO**k
        du=np.zeros(len(flat),complex);dv=du.copy()
        from three_phase_trap.direct_fem import exponents
        for j,(pu,pv) in enumerate(exponents(self.sector.degree)):
            if pu:du+=coeff[:,j]*pu*uv[:,0]**(pu-1)*uv[:,1]**pv
            if pv:dv+=coeff[:,j]*pv*uv[:,0]**pu*uv[:,1]**(pv-1)
        grad=np.einsum('ni,nij->nj',np.column_stack((du,dv)),self.inverse[ids])
        gx=co*grad[:,0]-si*grad[:,1];gy=si*grad[:,0]+co*grad[:,1]
        gradient=np.column_stack((gx,gy))*(RHO**k)[:,None]
        return values.reshape(xy.shape[:-1]),gradient.reshape(xy.shape)


def ring_points(radii,ntheta=256,offset=.317):
    theta=(np.arange(ntheta)+offset)*2*math.pi/ntheta
    return np.concatenate([r*np.column_stack((np.cos(theta),np.sin(theta))) for r in radii])


def build(rod,h):
    directory=folder(rod,h);directory.mkdir(parents=True,exist_ok=True)
    source={str(p.relative_to(ROOT)).replace('\\','/'):c.sha(p) for p in
            [Path(__file__),ROOT/'src/three_phase_trap/direct_fem.py',ROOT/'src/three_phase_trap/gmsh_mesh.py',ROOT/'src/three_phase_trap/rf_reconstruction.py']}
    signature=dict(rod_radius_mm=rod,mesh_um=h,degree=4,reference_radius_m=.008,
                   sources=source,character=[RHO.real,RHO.imag],geometry_order=1,
                   normalization='unit electrode H; Phi/U=Im(H exp(i*tau))')
    frozen(directory/'signature.json',signature)
    if rod!=1.5 and not (directory/'solve.json').exists():
        mesh=directory/'mesh/trap.msh'
        if not mesh.with_suffix('.json').exists():
            settings=c.read_json(ROOT/f'outputs/meshes/gmsh_{h}um/trap.json')['mesh_settings']
            settings['mesh_file']=mesh.relative_to(ROOT).as_posix()
            config=ProjectConfig(geometry=GeometryConfig(electrode_radius=rod*1e-3),mesh=MeshConfig(**settings))
            print(f'r={rod} h={h}: generating tagged geometry',flush=True)
            generate_mesh_artifacts(config,ROOT)
        tick=time.perf_counter();print(f'r={rod} h={h}: solving native P4',flush=True)
        sector=solve_sector(mesh.with_name('sector.msh'),4)
        sector.save(directory/'sector_solution.npz')
        c.atomic_json(directory/'solve.json',dict(sector_sha256=c.sha(directory/'sector_solution.npz'),
            full_mesh_sha256=c.sha(mesh),sector_mesh_sha256=c.sha(mesh.with_name('sector.msh')),
            diagnostics=sector.diagnostics,wall_seconds=time.perf_counter()-tick,signature=signature))
    sector=verified_sector(rod,h);sampler=SectorSampler(sector)
    # Preserve the exact old full-complex N48 baseline, rather than refitting it.
    train=ring_points([.0005,.0015,.003,.0045,.006,.0075])
    values,_=sampler.sample(train)
    for order in (48,96):
        path=directory/f'N{order}.json'
        if path.exists():continue
        if rod==1.5 and order==48:
            original=assets(rod,h)[1].parent/'diagnostic_N48.json'
            path.write_bytes(original.read_bytes())
        else:
            q,condition=fit_harmonic_quadratures(train,values.imag,values.real,order,.008)
            RFReconstruction(q,.008,dict(rod_radius_mm=rod,mesh_um=h,degree=4,all_complex_modes_retained=True,
                sector_sha256=c.sha(assets(rod,h)[1]),design_condition=condition,train_radii_m=[.0005,.0015,.003,.0045,.006,.0075],
                train_points=256*6)).save(path)
    c.atomic_json(directory/'complete.json',dict(status='PASS',baseline_reused=rod==1.5,
        asset_paths=[p.relative_to(ROOT).as_posix() for p in assets(rod,h)],
        asset_sha256=[c.sha(p) for p in assets(rod,h)],
        reconstruction_sha256={f'N{k}':c.sha(directory/f'N{k}.json') for k in (48,96)}))
    print(f'r={rod} h={h}: field complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--rod',nargs='+',type=float,default=[1.5,.3,.6,1.9]);p.add_argument('--mesh',nargs='+',type=int,default=[50,35]);args=p.parse_args()
    for rod in args.rod:
        for h in args.mesh:build(rod,h)
