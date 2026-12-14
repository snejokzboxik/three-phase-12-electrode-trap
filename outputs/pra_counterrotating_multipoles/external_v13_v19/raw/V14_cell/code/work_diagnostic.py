import numpy as np,pandas as pd
from scipy.integrate import solve_ivp
from cell import jobs,D
P=D.parent;starts=np.loadtxt(D/'starts_focus.txt');rows=[]
for id,g,eta,phase,terms in jobs():
 if id not in [3,5,131,78]:continue
 ref=pd.read_csv(P/'provenance'/f'V11_RF128_{id}.csv').iloc[:512];cell=pd.read_csv(D/f'out_{id}_65_32_512_0_8_1.csv');eligible=np.where((ref.status==0)&(cell.status==1)&(ref.exit_rf>5)&(ref.exit_rf<70))[0];chosen=eligible[:3];p=min(k for k,a,b in terms);omega=1/p
 def components(t,z):
  E=np.exp(1j*(t+phase));a=0j;V=0.;work=0.
  for k,f,h in terms:
   A=f*E.conjugate();B=h*E;a+=(A+B)*z**(k-1);V+=((A+B)*z**k/k).real;work+=(1j*((k*omega-1)*A+(k*omega+1)*B)*z**k/k).real
  return -a.conjugate(),V,work
 def fun(t,y):
  a,V,w=components(t,complex(y[0],y[1]));return [y[2],y[3],a.real,a.imag,w]
 def event(t,y):return 1-y[0]**2-y[1]**2
 event.terminal=True;event.direction=-1
 for i in chosen:
  x,y,u,v=starts[i];z=complex(x,y);v=g*np.sqrt(eta)*complex(u,v);E=np.exp(1j*phase);f=0j;df=0j;dt=0j
  for k,a,b in terms:
   a*=E.conjugate();b*=E;f+=(a+b)*z**(k-1);df+=(k-1)*(a+b)*z**(k-2);dt+=1j*(b-a)*z**(k-1)
  lab=z+f.conjugate();vel=v+(df*v+dt).conjugate();s=solve_ivp(fun,(0,2*np.pi*100),[lab.real,lab.imag,vel.real,vel.imag,0],method='DOP853',rtol=2e-11,atol=2e-13,max_step=2*np.pi/32,events=event,dense_output=True);t=s.t;y=s.y;V=np.array([components(tt,complex(xx,yy))[1] for tt,xx,yy in zip(t,y[0],y[1])]);H=.5*(y[2]**2+y[3]**2)-omega*(y[0]*y[3]-y[1]*y[2])+V;error=np.max(abs(H-H[0]-y[4]));rows.append(dict(id=id,start=i,rf128_exit=ref.exit_rf.iloc[i],adaptive_exit=s.t[-1]/2/np.pi,event=bool(len(s.t_events[0])),max_abs_work=np.max(abs(y[4])),final_work=y[4,-1],energy_balance_error=error));np.savetxt(D/f'work_{id}_{i}.csv',np.c_[t/(2*np.pi),y.T,H],delimiter=',',header='RF,x,y,vx,vy,work,Hrot',comments='')
pd.DataFrame(rows).to_csv(D/'work_summary.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
