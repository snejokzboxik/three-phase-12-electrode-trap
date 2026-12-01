import numpy as np,pandas as pd,time
from scipy.integrate import solve_ivp
from numba import njit
from average import deriv
@njit(cache=True)
def rhs(t,y,k,p,c):
 z=y[0]+1j*y[1];pp,cc,_,_=deriv(z,p,c);f=-k*(pp*np.sin(t)+cc*np.cos(t)).conjugate();return np.array([y[2],y[3],f.real,f.imag])
def event(t,y,*args):return y[0]**2+y[1]**2-1
event.terminal=True;event.direction=1
if __name__=='__main__':
 s=pd.read_csv('starts.csv').values;co=np.load('coeff.npy');r64=pd.read_csv('rf_64_0_58.csv');r128=pd.read_csv('rf_128_0_36.csv');r=r64.merge(r128,on=['case','id'],suffixes=('_64','_128'));rows=[]
 # two discrepant standing controls, plus four baseline sample IDs with both classifications.
 tests=[]
 for i in [31,33,35]:
  x=r[(r.case==i)&(r.status_64!=r.status_128)];tests.append((i,int(x.id.iloc[0])))
 for i,st in [(28,0),(32,0),(33,1)]:
  x=r[(r.case==i)&(r.status_64==st)&(r.status_128==st)];tests.append((i,int(x.id.iloc[0])))
 for i,j in tests:
  k=co[i,0];p=co[i,1:12];c=co[i,12:23];tic=time.time(); sol=solve_ivp(rhs,(0,2*np.pi*1000),s[j],args=(k,p,c),method='DOP853',rtol=2e-10,atol=2e-12,max_step=2*np.pi/32,events=event)
  a=r[(r.case==i)&(r.id==j)].iloc[0];rows.append([i,j,int(a.status_64),int(a.status_128),1 if sol.status==1 else 0 if sol.success else 2,sol.t[-1]/(2*np.pi),sol.nfev,time.time()-tic]);print(rows[-1],flush=True)
 pd.DataFrame(rows,columns='case id status64 status128 status_DOP853 final_rf nfev seconds'.split()).to_csv('dop853_selected_check.csv',index=False)
