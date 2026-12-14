"""Independent full-domain P4 Dirichlet solve versus cyclic sector solution."""
from dataclasses import replace
from pathlib import Path
import math
import numpy as np
from scipy.sparse.linalg import splu
from skfem import Basis,MeshTri,ElementTriP4,asm
import matplotlib.tri as mtri
import build_geometry_fem as e
c=e.c
from three_phase_trap.fem import laplace_form
from three_phase_trap.direct_fem import canonical_nodal_values,vandermonde,exponents,solve_sector
from three_phase_trap.gmsh_mesh import generate_mesh_artifacts,load_gmsh_mesh
from three_phase_trap.config import ProjectConfig,GeometryConfig,MeshConfig
OUT=e.OUT/'full_P4_control'


def main():
    OUT.mkdir(parents=True,exist_ok=True);path=OUT/'mesh/trap.msh'
    if not path.with_suffix('.json').exists():
        settings=MeshConfig(resolution=.0004,outer_resolution=.0006,backend='gmsh',mesh_file=path.relative_to(e.ROOT).as_posix())
        generate_mesh_artifacts(ProjectConfig(geometry=GeometryConfig(),mesh=settings),e.ROOT)
    sector=solve_sector(path.with_name('sector.msh'),4)
    trap=load_gmsh_mesh(path);mesh=MeshTri(trap.points.T,trap.triangles.T,sort_t=True)
    basis=Basis(mesh,ElementTriP4(),intorder=8);K=asm(laplace_form,basis)
    fixed=[];values=np.zeros(basis.N,complex)
    for nodes,value in [(trap.outer_nodes,0j)]+[(trap.electrode_nodes[j],e.RHO**j) for j in range(12)]:
        mask=np.zeros(mesh.nvertices,bool);mask[nodes]=True
        facets=np.flatnonzero(mask[mesh.facets[0]]&mask[mesh.facets[1]])
        dofs=basis.get_dofs(facets=facets).all();fixed.extend(dofs);values[dofs]=value
    interior=np.setdiff1d(np.arange(basis.N),np.unique(fixed));rhs=-(K@values)[interior]
    lu=splu(K[interior][:,interior].tocsc())
    values[interior]=lu.solve(rhs.real)+1j*lu.solve(rhs.imag)
    residual=(K@values)[interior]
    nodal=canonical_nodal_values(basis,values)
    coeff=np.linalg.solve(vandermonde(basis.elem.doflocs,4),nodal.T).T
    points=e.ring_points([.001,.004,.006,.0075,.008],193,.271)
    finder=mtri.Triangulation(*mesh.p,mesh.t.T).get_trifinder();ids=finder(*points.T)
    v=mesh.p.T[mesh.t.T];inverse=np.linalg.inv(np.swapaxes(v[:,1:]-v[:,[0]],1,2));uv=np.einsum('nij,nj->ni',inverse[ids],points-v[ids,0])
    full=np.sum(coeff[ids]*vandermonde(uv,4),axis=1);du=np.zeros(len(points),complex);dv=du.copy()
    for j,(pu,pv) in enumerate(exponents(4)):
        if pu:du+=coeff[ids,j]*pu*uv[:,0]**(pu-1)*uv[:,1]**pv
        if pv:dv+=coeff[ids,j]*pv*uv[:,0]**pu*uv[:,1]**(pv-1)
    gradient=np.einsum('ni,nij->nj',np.column_stack((du,dv)),inverse[ids])
    reduced,rg=e.SectorSampler(sector).sample(points)
    err=float(np.linalg.norm(full-reduced)/np.linalg.norm(full));gerr=float(np.linalg.norm(gradient-rg)/np.linalg.norm(gradient))
    record=dict(status='PASS' if err<1e-8 and gerr<1e-8 else 'REVIEW_REQUIRED',mesh_um=400,degree=4,
        full_dofs=int(basis.N),full_triangles=int(mesh.nelements),sector_dofs=int(sector.diagnostics['sector_dofs']),
        potential_relative_rms=err,gradient_relative_rms=gerr,
        potential_max_abs_unit_V=float(abs(full-reduced).max()),gradient_max_abs_unit_V_m=float(abs(gradient-rg).max()),
        full_residual_max=float(abs(residual).max()),points=len(points),
        full_boundary='all twelve electrodes H_j=exp(-2*pi*i*j/3), grounded outer; independent full-domain real stiffness LU solves',
        scope='same coarse P4 Galerkin space; validates sector reduction and boundary law, not h35 accuracy',
        source_sha256=c.sha(Path(__file__)),mesh_sha256=c.sha(path))
    np.savez_compressed(OUT/'comparison.npz',points_m=points,full_H=full,sector_H=reduced,full_gradient=gradient,sector_gradient=rg)
    c.atomic_json(OUT/'audit.json',record);print(c.encode(record).decode())


if __name__=='__main__':main()
