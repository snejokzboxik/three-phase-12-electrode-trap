"""Linear RF propagator for pure quadrupoles. No fit. Sampling within RF period validated at 64/128/256 phases."""
import numpy as np,pandas as pd,json,time
from scipy.integrate import solve_ivp
from pathlib import Path
P=Path(__file__).resolve().parents[1];D=P/'data';rows=json.loads((D/'protocol.json').read_text())['rows'];focus=json.loads((D/'focus_protocol.json').read_text())['ids'];out=[]
def run(r,starts,steps):
 terms=r['terms'];f=sum(complex(a,b) for k,a,b,c,d in terms);h=sum(complex(c,d) for k,a,b,c,d in terms);phi=r['phase'];p=np.exp(1j*phi);d=f/p+h*p;dt=1j*(h*p-f/p);Z=starts[:,0]+1j*starts[:,1];V=r['g']*np.sqrt(r['eta'])*(starts[:,2]+1j*starts[:,3]);z=Z+np.conj(d*Z);v=V+np.conj(dt*Z+d*V);y=np.c_[z.real,z.imag,v.real,v.imag];keep=np.abs(z)<1;active=np.flatnonzero(keep)
 def rhs(t,u):
  a=f*np.exp(-1j*(t+phi))+h*np.exp(1j*(t+phi));M=u.reshape(4,4);B=np.array([[0,0,1,0],[0,0,0,1],[-a.real,a.imag,0,0],[a.imag,a.real,0,0]]);return (B@M).ravel()
 ts=np.linspace(0,2*np.pi,steps+1);sol=solve_ivp(rhs,[0,2*np.pi],np.eye(4).ravel(),t_eval=ts,rtol=2e-13,atol=2e-15,method='DOP853');assert sol.success;M=sol.y.T.reshape(-1,4,4);X=M[:,0,:].T.copy();Y=M[:,1,:].T.copy();end=M[-1].T.copy();ys=y[active]
 for i in range(1000):
  if len(active)==0:break
  # exact-in-time fundamental solution sampled on within-period grid; period propagation preserves phase
  x=ys@X;yy=ys@Y;alive=np.max(x*x+yy*yy,axis=1)<1;keep[active[~alive]]=False;active=active[alive];ys=ys[alive]@end
 return keep
for r in rows:
 if any(k!=2 for k,*_ in r['terms']):continue
 for use_focus in ([False,True] if r['id'] in focus else [False]):
  i=r['id'];s=r['source'];starts=np.loadtxt(D/('starts_focus.txt' if use_focus else f'starts_{s}.txt'));rfpath=D/(f'focus_rf128/{i}.csv' if use_focus else f'rf_history/{i}.csv' if s=='history' else f'rf_mixed/{r["old_id"]}.csv' if s=='mixed' else f'rf128/{i}.csv' if (D/f'rf128/{i}.csv').exists() else f'rf64/{i}.csv');y=(pd.read_csv(rfpath).status==1).to_numpy();t=time.perf_counter();a=run(r,starts,64);b=run(r,starts,128);c=run(r,starts,256);out.append(dict(id=i,focus=use_focus,label=r['label'],N=len(y),RF=100*y.mean(),linear64=100*a.mean(),linear128=100*b.mean(),linear256=100*c.mean(),fate128_256=100*np.mean(b!=c),fateRF_linear256=100*np.mean(y!=c),wall_s=time.perf_counter()-t));pd.DataFrame(dict(id=np.arange(len(y)),RF=y.astype(int),linear64=a.astype(int),linear128=b.astype(int),linear256=c.astype(int))).to_csv(D/f'linear_quad_{"focus" if use_focus else "main"}_{i}.csv',index=False);print(out[-1],flush=True)
pd.DataFrame(out).to_csv(D/'linear_quad_summary.csv',index=False)
