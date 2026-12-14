from pathlib import Path
import numpy as np,pandas as pd
from scipy.integrate import solve_ivp
from model import G,aperture,classify,potential
D=Path(__file__).resolve().parents[1]/'data'/'boundary';F=D/'orbits';F.mkdir(exist_ok=True)
regimes=[(3,4,2,.25,13),(4,12,2,1.,10),(4,8,1,1.,12)]
def acceleration(z,t,p,n,g,b):return -g*np.conj(1j*np.exp(-1j*t)*z**(p-1)-1j*b*np.exp(1j*t)*z**(n-1))
def jac(z,t,p,n,g,b):return -g*np.conj(1j*(p-1)*np.exp(-1j*t)*z**(p-2)-1j*b*(n-1)*np.exp(1j*t)*z**(n-2))
def time_deriv(z,t,p,n,g,b):return -g*np.conj(np.exp(-1j*t)*z**(p-1)+b*np.exp(1j*t)*z**(n-1))
def lift(z,u,p,n,g,b):return z-acceleration(z,0,p,n,g,b),u-jac(z,0,p,n,g,b)*np.conj(u)-time_deriv(z,0,p,n,g,b)
def invert(x,v,t,p,n,g,b):
 z=x
 for _ in range(150):
  zz=x+acceleration(z,t,p,n,g,b)
  if abs(zz-z)<1e-13:z=zz;break
  if abs(zz)>1.5:return np.nan+1j*np.nan,np.nan+1j*np.nan
  z=zz
 else:return np.nan+1j*np.nan,np.nan+1j*np.nan
 c=jac(z,t,p,n,g,b);w=v+time_deriv(z,t,p,n,g,b)
 if abs(c)>=1:return np.nan+1j*np.nan,np.nan+1j*np.nan
 return z,(w+c*np.conj(w))/(1-abs(c)**2)
rows=[]
for i,(p,n,s,eta,bb) in enumerate(regimes):
 g=G*[.5,1,2][s];b=bb/10;st=np.loadtxt(D/f'starts_{i}.txt');a=pd.read_csv(D/f'{i}/standard/{p}_{n}_{s}_{bb}.csv');e=pd.read_csv(D/f'{i}/extended/{p}_{n}_{s}_{bb}.csv');pred=classify(st,p,n,g,b,True);sel=a[(a.status==0)&pred].sort_values(['exit_rf','id']).head(4);a_eff=aperture(p,n,g,b)
 for row in sel.itertuples():
  x,y,u,v=st[row.id];z0=x+1j*y;U0=g*(u+1j*v);z,vv=lift(z0,U0,p,n,g,b)
  def fun(t,y):
   z=y[0]+1j*y[1];aa=acceleration(z,t,p,n,g,b);return [y[2],y[3],aa.real,aa.imag]
  def event(t,y):return np.hypot(*y[:2])-1
  event.terminal=True;event.direction=1
  sol=solve_ivp(fun,(0,2*np.pi*min(1000,max(50,row.exit_rf+3))),[z.real,z.imag,vv.real,vv.imag],method='DOP853',rtol=2e-10,atol=2e-12,max_step=2*np.pi/32,events=event,dense_output=True)
  end=sol.t[-1];ts=np.linspace(0,end,max(50,int(end/(2*np.pi)*64)+1));Y=sol.sol(ts);Z=[];V=[]
  for t,y in zip(ts,Y.T):
   z,vv=invert(y[0]+1j*y[1],y[2]+1j*y[3],t,p,n,g,b);Z.append(z);V.append(vv)
  Z=np.array(Z);V=np.array(V);rr=abs(Z);energy=abs(V/g)**2+potential(rr,p,n,b);L=np.imag(np.conj(Z)*V/g);E0=abs(U0/g)**2+potential(abs(z0),p,n,b);L0=np.imag(np.conj(z0)*U0/g);margin=potential(a_eff,p,n,b)+L0**2/a_eff**2-E0
  valid=np.isfinite(rr);table=pd.DataFrame(dict(rf=ts/(2*np.pi),lab_r=np.hypot(Y[0],Y[1]),inverse_r=rr,H=energy,L=L,x=Y[0],y=Y[1],inverse_x=Z.real,inverse_y=Z.imag));table.to_csv(F/f'{i}_{row.id}.csv',index=False)
  rows.append(dict(regime=i,p=p,n=n,eta=eta,scale=[.5,1,2][s],b=b,id=row.id,margin=margin,original_exit_rf=row.exit_rf,adaptive_exit_rf=end/(2*np.pi),adaptive_exit=bool(len(sol.t_events[0])),extended_retained=bool(e.loc[row.id,'status']==1),inverse_valid_pct=100*valid.mean(),inverse_r_exit=rr[-1],effective_a=a_eff,H0=E0,H_exit=energy[-1],L0=L0,L_exit=L[-1],max_inverse_r=np.nanmax(rr),file=f'{i}_{row.id}.csv'))
pd.DataFrame(rows).to_csv(F/'summary.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
