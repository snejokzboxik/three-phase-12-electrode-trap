import numpy as np,pandas as pd
from scipy.integrate import solve_ivp
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'data';starts=np.loadtxt(r/'starts_focus.txt');rows=[]
for line in (r/'jobs_focus.txt').read_text().splitlines():
 q=line.split(); id=int(q[0]);
 if id not in [3,5,78,131]:continue
 g,eta,phase=map(float,q[1:4]); terms=np.array(q[5:],float).reshape(-1,5); p=int(terms[0,0]);omega=1/p; K=terms[:,0].astype(int); f=(terms[:,1]+1j*terms[:,2])*np.exp(-1j*phase);h=(terms[:,3]+1j*terms[:,4])*np.exp(1j*phase)
 def force(z,t,rot):
  b=f*np.exp(1j*(K*rot-1)*t)+h*np.exp(1j*(K*rot+1)*t);return -np.conj(np.sum(b*z**(K-1)))
 def energy(w,P,t):return .5*abs(P)**2-omega*np.imag(np.conj(w)*P)+np.real(np.sum((f*np.exp(1j*(K*omega-1)*t)+h*np.exp(1j*(K*omega+1)*t))*w**K/K))
 def rhs(t,y,rot):
  z=complex(*y[:2]);P=complex(*y[2:4]);v=P-1j*rot*z;acc=force(z,t,rot)-1j*rot*P
  work=np.real(np.sum(1j*((K*rot-1)*f*np.exp(1j*(K*rot-1)*t)+(K*rot+1)*h*np.exp(1j*(K*rot+1)*t))*z**K/K));return [v.real,v.imag,acc.real,acc.imag,work]
 def event(t,y):return 1-y[0]**2-y[1]**2
 event.terminal=True;event.direction=-1
 for i in [0,1]:
  a=starts[i];z=complex(*a[:2]);v=g*np.sqrt(eta)*complex(*a[2:]);d=np.sum((f+h)*z**(K-1));dd=np.sum((K-1)*(f+h)*z**(K-2));dt=np.sum(1j*(h-f)*z**(K-1));z+=0 # use original center in preceding derivatives
  zz=z+np.conj(d);vv=v+np.conj(dd*v+dt);y0=[zz.real,zz.imag,vv.real,vv.imag,0.]
  if abs(zz)>=1:continue
  sol=[]
  for rot in [0.,omega]:sol.append(solve_ivp(lambda t,y:rhs(t,y,rot),[0,12*2*np.pi],y0,rtol=2e-11,atol=2e-13,method='DOP853',max_step=.3,events=event,dense_output=True))
  t=np.linspace(0,min(s.t[-1] for s in sol),401);x,y=sol[0].sol(t),sol[1].sol(t);w=y[0]+1j*y[1];P=y[2]+1j*y[3];z=x[0]+1j*x[1];v=x[2]+1j*x[3];H=np.array([energy(a,b,c) for a,b,c in zip(w,P,t)]);err=H-H[0]-y[4];rows.append(dict(id=id,start=i,lab_exit_rf=sol[0].t[-1]/2/np.pi,rot_exit_rf=sol[1].t[-1]/2/np.pi,max_position_difference=max(abs(z-w*np.exp(1j*omega*t))),max_velocity_difference=max(abs(v-P*np.exp(1j*omega*t))),max_energy_balance_error=max(abs(err)),max_energy_change=max(abs(H-H[0]))))
pd.DataFrame(rows).to_csv(r/'adaptive_direct.csv',index=False); print(pd.DataFrame(rows).groupby('id').max().to_string())
