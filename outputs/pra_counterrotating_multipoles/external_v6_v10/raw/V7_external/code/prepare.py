from pathlib import Path
import numpy as np
from scipy.stats import qmc
import json
D=Path(__file__).resolve().parents[1]/'data';D.mkdir(exist_ok=True)
pairs=[(3,4),(5,8),(5,10)]; scales=[.5,1,2];G=4*.541339569943*.009546882869
CHI=.244
u=np.concatenate([qmc.Sobol(4,scramble=True,seed=20271206+104729*k).random_base2(6) for k in range(8)])
r=.9375*np.sqrt(u[:,0]); a=2*np.pi*u[:,1]; v=np.sqrt(u[:,2]); b=2*np.pi*u[:,3]
z=np.c_[r*np.cos(a),r*np.sin(a),v*np.cos(b),v*np.sin(b)]
jobs=[(p,n,s,b) for p,n in pairs for s in range(3) for b in range(16) if b or (p,n)!=(5,10)]
refs=set();pred=[]
for p,n in pairs:
 for s,sc in enumerate(scales):
  g=G*sc; bs=[b for b in range(16) if g*(p-1+b/10*(n-1))<=CHI+1e-14]; k=max(bs,default=0)
  pred.append(dict(p=p,n=n,scale=sc,beta_pred=k/10,chi=g*(p-1+k/10*(n-1)),base_feasible=g*(p-1)<=CHI))
  for b in {0,k,15}:refs.add((p,8 if p==5 and b==0 else n,s,b))
np.savetxt(D/'jobs.txt',jobs,fmt='%d');np.savetxt(D/'reference_jobs.txt',sorted(refs),fmt='%d')
for e,eta in [('025',.25),('2',2.)]:
 zz=z.copy();zz[:,2:]*=np.sqrt(eta);np.savetxt(D/f'starts_eta{e}.txt',zz,fmt='%.17g')
 for folder in ['rf64','rf128','dop64']:(D/f'eta{e}'/folder).mkdir(parents=True,exist_ok=True)
(D/'protocol.json').write_text(json.dumps(dict(pairs=pairs,scales=scales,eta=[.25,2],beta_grid=[b/10 for b in range(16)],g_ref=G,chi_frozen=CHI,phase=0,rho_i=.9375,seed=20271206,scramble_stride=104729,scrambles=8,points_per_scramble=64,horizon_rf=1000,steps=[64,128],reference_steps=64,predictions=pred,primary_metrics=['paired gain vs beta0','regret vs same-grid maximum (descriptive)','comparison to beta0.7 and beta1.5','pointwise scramble-t interval','step sensitivity'],notes='Fixed leading field; eta scales velocities relative to g_p; V7 uses previously unseen pairs and energies proposed in V6. No refit. Grid maximum on same test starts is optimistic. Reference fixed-step DOP853 tableau with same Hermite event detector.'),indent=2))
