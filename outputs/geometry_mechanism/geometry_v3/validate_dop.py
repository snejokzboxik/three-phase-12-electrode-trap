import json, numpy as np,pandas as pd
from scipy.integrate import solve_ivp
from dop853_numba import run,first_bern,force,TRANS
# Known double crossing of a polynomial within the step, both endpoints inside.
p=np.zeros(15);p[:3]=[-.1875,1.,-1.];b=TRANS@p;root=first_bern(b,0.,1.,25);assert abs(root-.25)<4e-8
p=np.zeros(15);p[0]=-.01;assert first_bern(TRANS@p,0.,1.,25)==-1
# Free-flight first crossing: compare analytic quadratic root for 32 independent starts.
s=pd.read_csv('starts.csv').values[:32];co=np.load('control_coeff.npy');free=co[0].copy();free[0]=0.;f=run(s,free,16,2e-10,2e-12);r=s[:,:2];v=s[:,2:];a=(v*v).sum(1);b2=(r*v).sum(1);c=(r*r).sum(1)-1;expected=(-b2+np.sqrt(b2*b2-a*c))/a/(2*np.pi);err=float(np.max(abs(f[:,1]-expected)));assert np.all(f[:,0]==1) and err<1e-7
# Cross-check with independent SciPy DOP853, event roots on sign crossings; not an exhaustive dense-event reference.
rows=[]
for ci in [0,2,10]:
 c=co[ci]; k=c[0];p=c[1:12];q=c[12:23];isd=c[24]>0
 def rhs(t,y):
  z=complex(y[0],y[1]);ff=force(z,t,k,p,q,isd);return [y[2],y[3],ff.real,ff.imag]
 def event(t,y):return y[0]**2+y[1]**2-1
 event.terminal=True;event.direction=1
 ref=run(s[:2],c,16,2e-10,2e-12)
 for j in range(2):
  sol=solve_ivp(rhs,(0,2*np.pi*1000),s[j],method='DOP853',rtol=2e-10,atol=2e-12,max_step=2*np.pi/16,events=event);st=1 if sol.status==1 else 0 if sol.success else 2;tt=sol.t[-1]/(2*np.pi) if st==1 else -1;rows.append(dict(case=ci,id=j,status_scipy=st,status_numba=int(ref[j,0]),exit_scipy_rf=tt,exit_numba_rf=float(ref[j,1])));assert st==int(ref[j,0])
pd.DataFrame(rows).to_csv('dop_independent_tests.csv',index=False)
from pathlib import Path
Path('validation_v3.json').write_text(json.dumps(dict(hidden_polynomial_crossing_rf_fraction=root,free_flight_n=32,free_flight_max_abs_RF=err,scipy_status_matches=6,scipy_cases=rows),indent=2));print('free flight max RF error:',err,'; hidden root:',root,'; SciPy status matches 6/6')
