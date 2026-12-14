from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.integrate import solve_ivp
D=Path(__file__).resolve().parents[1]/'data'; cfg=json.loads((D/'protocol.json').read_text()); G=cfg['g_ref']; pairs=[tuple(p) for p in cfg['pairs']]; rng=np.random.default_rng(20291206)
def pot(z,t,p,n,g,b):return g*np.real(1j*np.exp(-1j*t)*z**p/p-1j*b*np.exp(1j*t)*z**n/n)
def acc(z,t,p,n,g,b):return -g*np.conj(1j*np.exp(-1j*t)*z**(p-1)-1j*b*np.exp(1j*t)*z**(n-1))
def launch(x,p,n,g,b):
 z=complex(x[0],x[1]);vel=g*complex(x[2],x[3]);q=1j*((p-1)*z**(p-2)-b*(n-1)*z**(n-2));xi=-acc(z,0,p,n,g,b); jac=g*np.conj(q*vel); xit=g*np.conj(z**(p-1)+b*z**(n-1)); z0=z+xi;v0=vel+jac+xit;return [z0.real,z0.imag,v0.real,v0.imag]
def event(t,y):return y[0]**2+y[1]**2-1
event.terminal=True;event.direction=1
err=[];avgerr=[];jerr=[];chierr=[];controls=[]
for p,n in pairs:
 for _ in range(60):
  z=.95*np.sqrt(rng.random())*np.exp(2j*np.pi*rng.random());t=2*np.pi*rng.random();g=G;b=rng.uniform(0,1.5);h=1e-6
  a=acc(z,t,p,n,g,b); fd=-(pot(z+h,t,p,n,g,b)-pot(z-h,t,p,n,g,b))/(2*h)-1j*(pot(z+1j*h,t,p,n,g,b)-pot(z-1j*h,t,p,n,g,b))/(2*h);err.append(abs(a-fd))
  ts=np.linspace(0,2*np.pi,256,endpoint=False);num=np.mean(abs(acc(z,ts,p,n,g,b))**2);ex=g*g*(abs(z)**(2*p-2)+b*b*abs(z)**(2*n-2));avgerr.append(abs(num-ex));vel=complex(*rng.normal(size=2));dq=1j*((p-1)*z**(p-2)-b*(n-1)*z**(n-2));jerr.append(abs(((-acc(z+h*vel,0,p,n,g,b))-(-acc(z-h*vel,0,p,n,g,b)))/(2*h)-g*np.conj(dq*vel)));H=g*np.abs(1j*np.exp(-1j*ts)*(p-1)*z**(p-2)-1j*b*np.exp(1j*ts)*(n-1)*z**(n-2));exact=g*((p-1)*abs(z)**(p-2)+b*(n-1)*abs(z)**(n-2));chierr.append((exact-H.max())/max(exact,1e-20))
 for e,eta in [('025',.25),('2',2.)]:
  k=round(10*next(x['beta_pred'] for x in cfg['predictions'] if (x['p'],x['n'],x['scale'])==(p,n,2)));g=2*G;b=k/10; starts=np.loadtxt(D/f'starts_eta{e}.txt');a=pd.read_csv(D/f'eta{e}'/'rf128'/f'{p}_{n}_2_{k}.csv');r=a[(a.status==0)&(a.exit_rf>.02)].sort_values('exit_rf').iloc[0];i=int(r.id)
  def fun(t,y):
   a=acc(complex(y[0],y[1]),t,p,n,g,b);return [y[2],y[3],a.real,a.imag]
  sol=solve_ivp(fun,(0,2*np.pi*(r.exit_rf+3)),launch(starts[i],p,n,g,b),method='DOP853',rtol=2e-10,atol=2e-12,max_step=2*np.pi/32,events=event)
  v=float(sol.t_events[0][0]/(2*np.pi)) if len(sol.t_events[0]) else None;controls.append(dict(p=p,n=n,eta=eta,beta=b,id=i,y128_exit=float(r.exit_rf),adaptive_dop853_exit=v,difference_rf=None if v is None else v-float(r.exit_rf)))
assert max(err)<1e-9 and max(avgerr)<1e-14 and max(jerr)<1e-8 and max(chierr)<.002
assert all(c['adaptive_dop853_exit'] is not None and abs(c['difference_rf'])<.01 for c in controls),controls
report={'max_force_finite_difference_abs':max(err),'max_rf_mean_square_abs':max(avgerr),'max_micromotion_Jacobian_abs':max(jerr),'max_relative_time_grid_gap_to_exact_gradient_max':max(chierr),'adaptive_early_exit_controls':controls,'scope':'Independent analytic complex RHS, selected early exits only; fixed-step ensemble controls are separate.'};(D/'unit_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
