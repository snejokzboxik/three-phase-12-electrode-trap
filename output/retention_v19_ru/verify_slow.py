"""Independent implementation of the archived noncentral scheme on selected conditions."""
from pathlib import Path
import numpy as np, pandas as pd, json,sys
out=Path(__file__).resolve().parent
repo=out.parents[1]
sys.path.insert(0,str(repo/'src'))
from three_phase_trap.refined_averaging import gradient_variation_bound,corrected_centre_state
from scipy.ndimage import map_coordinates
root=repo/'outputs/pra_counterrotating_multipoles'
base=root/'external_v6_v10/raw/V10_general'
n=root/'external_v13_v19/raw/V19_research/data'
actual=pd.read_csv(n/'dynamic_individual.csv')
def replay(r,start,T,split):
 t=r['terms']
 x=np.linspace(-1.01,1.01,401)
 grid=gradient_variation_bound(t,x[None,:]+1j*x[:,None])
 st=start.copy()
 st[:,2:]*=r['g']*np.sqrt(r['eta'])
 x,y,u,v=corrected_centre_state(t,st,r['phase']).T
 z=x+1j*y
 vel=u+1j*v
 idx=np.arange(len(z))
 dt=np.pi/16
 terms=[(k-2,complex(a,b),complex(c,d)) for k,a,b,c,d in t]
 for j in range(32*T+1):
  f=h=df=dh=0
  for l,a,b in terms:
   w=z**l
   f=f+a*w*z
   h=h+b*w*z
   df=df+(l+1)*a*w
   dh=dh+(l+1)*b*w
  D=map_coordinates(grid,(np.array([z.imag,z.real])+1.01)*(400/2.02),order=1,cval=1e30)
  ok=(abs(z)+abs(f)+abs(h)<1)&(abs(df)+abs(dh)+.5*D<=.27)
  acc=-(df.conjugate()*f+dh.conjugate()*h)
  if not ok.all():
   idx,z,vel,acc=idx[ok],z[ok],vel[ok],acc[ok]
  if not len(idx) or j==32*T:break
  if split:
   if j:vel+=acc*(.5*dt)
   vel+=acc*(.5*dt)
  else:vel+=acc*(dt if j else .5*dt)
  z+=dt*vel
 return np.isin(np.arange(len(st)),idx)
checks=[]
for i in [114,305,300,102,103]:
 folder=base if i<106 else base/'mixed_external' if i<300 else n
 proto='protocol.json' if i<300 else 'new_protocol.json'
 path='starts_holdout.txt' if i<106 else 'starts.txt' if i<300 else 'new_starts.txt'
 spec=next(x for x in json.loads((folder/proto).read_text())['rows'] if x['id']==i)
 y,w=[replay(spec,np.loadtxt(folder/path),1000 if i<300 else 5000,method) for method in [True,False]]
 a=actual[(actual.field==i)&(actual.dataset.isin(['v10_holdout','mixed_external','new_mixed']))].sort_values('start')
 assert len(y)==len(a)
 checks.append([i,len(y),int(y.sum()),int(a.V19.sum()),int(sum(y!=a.V19)),int(w.sum()),int(sum(w!=a.V19)),int(sum(w!=y))])
 pd.DataFrame(dict(start=a.start,RF=a.RF,archive=a.V19,split=y.astype(int),combined=w.astype(int))).to_csv(out/f'check_{i}.csv',index=False)
 print(checks[-1],flush=True)
 pd.DataFrame(checks,columns='field starts reproduced archived mismatches combined combined_mismatches split_vs_combined'.split()).to_csv(out/'slow_checks.csv',index=False)
