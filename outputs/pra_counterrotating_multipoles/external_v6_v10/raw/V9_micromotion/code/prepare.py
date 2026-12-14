from model import *
from pathlib import Path
from scipy.stats import qmc
import json
D=Path(__file__).resolve().parents[1]/'data'
pairs=[(2,6),(3,7),(5,9)]; energies=[.4,1.8]; scales=[.5,1,2]
rows=[]
for i,e in enumerate(energies):
 for name,seed,k in [('discovery',31061206,5),('confirm',31071206,7)]:
  u=np.concatenate([qmc.Sobol(4,scramble=True,seed=seed+104729*j).random_base2(k) for j in range(8)]);r=RHO*np.sqrt(u[:,0]);a=2*np.pi*u[:,1];v=np.sqrt(e*u[:,2]);b=2*np.pi*u[:,3];np.savetxt(D/f'{name}_{i}.txt',np.c_[r*np.cos(a),r*np.sin(a),v*np.cos(b),v*np.sin(b)],fmt='%.17g')
 jobs=set()
 for p,n in pairs:
  for s,scale in enumerate(scales):
   g=G*scale;old,new,micro,cap,sat,feasible=rules(p,n,g,e);rows.append(dict(i=i,p=p,n=n,s=s,scale=scale,g=g,eta=e,old=old,new=new,micro=micro,cap=cap,sat=sat,feasible=feasible))
   for b in set([0,3,6,9,12,15,old,new,micro]):jobs.add((p,n,s,b))
 np.savetxt(D/f'discovery_jobs_{i}.txt',sorted(jobs),fmt='%d')
 for f in ['discovery64','confirm128','confirm64','dop64']:(D/f'e{i}'/f).mkdir(parents=True,exist_ok=True)
(D/'protocol.json').write_text(json.dumps(dict(g_ref=G,chi=CHI,rho_i=RHO,pairs=pairs,energies=energies,scales=scales,seed_discovery=31061206,seed_confirm=31071206,scrambles=8,points_discovery=32,points_confirm=128,horizon=1000,phase=0,grid=GRID.tolist(),rows=rows,selection='No calibration; optimize conservative aperture surrogate on grid within old chi cap. RF search on coarse grid plus rule points; smallest beta on ties. Independent confirmation.'),indent=2))
