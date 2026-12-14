from pathlib import Path
import numpy as np,json
from scipy.stats import qmc
D=Path(__file__).resolve().parents[1]/'data';D.mkdir(exist_ok=True)
G=4*.541339569943*.009546882869;chi=.244;rho=.9375
pairs=[(2,5),(4,6),(6,9)]; scales=[.5,1,2]; energies=[.5,1.5]; grid=list(range(16)); coarse=[0,2,4,6,8,10,12,14,15]
def predict(p,n,s,eta):
 g=G*scales[s]; sat=np.sqrt(max(0,(eta-1+rho**(2*p-2))/(1-rho**(2*n-2)))); cap=(chi/g-(p-1))/(n-1)
 feasible=[b for b in grid if b/10<=cap+1e-12]; old=max(feasible,default=0);new=min(old,int(np.ceil(10*sat-1e-12)))
 return dict(p=p,n=n,s=s,scale=scales[s],eta=eta,g=g,beta_sat=float(sat),beta_chi=float(cap),old=old,new=new,feasible=bool(feasible))
rows=[predict(p,n,s,e) for e in energies for p,n in pairs for s in range(3)]
(D/'protocol.json').write_text(json.dumps(dict(g_ref=G,chi=chi,rho_i=rho,pairs=pairs,scales=scales,energies=energies,horizon=1000,phase=0,grid=grid,coarse=coarse,discovery_seed=20301206,confirmation_seed=20311206,scramble_stride=104729,scrambles=8,points_discovery=64,points_confirmation=128,predictions=rows,selection='coarse grid + old/new rule points, smallest beta on ties; freeze chi and rules before runs; confirm selected candidate on fresh starts; 128 steps primary, 64 check; fixed leading amplitude, common centers'),indent=2))
for i,e in enumerate(energies):
 for name,seed,k in [('discovery',20301206,6),('confirm',20311206,7)]:
  u=np.concatenate([qmc.Sobol(4,scramble=True,seed=seed+104729*j).random_base2(k) for j in range(8)]);r=rho*np.sqrt(u[:,0]);a=2*np.pi*u[:,1];v=np.sqrt(e*u[:,2]);b=2*np.pi*u[:,3];np.savetxt(D/f'{name}_{i}.txt',np.c_[r*np.cos(a),r*np.sin(a),v*np.cos(b),v*np.sin(b)],fmt='%.17g')
 jobs=sorted({(r['p'],r['n'],r['s'],b) for r in rows if r['eta']==e for b in set(coarse+[r['old'],r['new']])});np.savetxt(D/f'discovery_jobs_{i}.txt',jobs,fmt='%d')
 for name in ['discovery128','confirm128','confirm64','dop64']:(D/f'e{i}'/name).mkdir(parents=True,exist_ok=True)
np.savetxt(D/'v7_jobs.txt',[(3,4,s,3) for s in range(3)],fmt='%d')
(D/'v7_retro128').mkdir(exist_ok=True)
