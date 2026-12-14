import numpy as np
from scipy.integrate import solve_ivp
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]; d=root/'data'; w=1.3512071919596578; w0=1-2*w
jobfile=sys.argv[1];
for steps in map(int,sys.argv[2:]):
 h=2*np.pi/steps; out=d/f'matrices_{steps}';out.mkdir(exist_ok=True)
 for line in (d/jobfile).read_text().splitlines():
  a=line.split(); id=int(a[0]); phase=float(a[3]); terms=np.array(a[5:],float).reshape(-1,5); f=sum(complex(b,c) for k,b,c,e,g in terms if k==2); g=sum(complex(e,h) for k,b,c,e,h in terms if k==2)
  def rhs(t,y):
   z=f*np.exp(-1j*(t+phase))+g*np.exp(1j*(t+phase)); A=np.array([[0,0,1,0],[0,0,0,1],[-z.real,z.imag,0,0],[z.imag,z.real,0,0]])
   return (A@y.reshape(4,4)).ravel()
  sol=solve_ivp(rhs,[0,2*np.pi],np.eye(4).ravel(),method='DOP853',rtol=3e-13,atol=3e-15,dense_output=True,max_step=0.05)
  # The frame angular velocity is determined by the largest coefficient (tie: F).
  dom=max([(abs(complex(b,c)),int(k),1) for k,b,c,e,g in terms]+[(abs(complex(e,g)),int(k),-1) for k,b,c,e,g in terms],key=lambda t:(t[0],t[2])); p=dom[1]; omega=dom[2]/p
  def R(t):
   c,s=np.cos(omega*t),np.sin(omega*t); return np.array([[c,s,0,0],[-s,c,0,0],[0,0,c,s],[0,0,-s,c]])
  mats=[]; coeff=[]
  for i in range(p*steps):
   base=i%steps; t0=i*h; t=(base+np.array([0,w/2,.5,1-w/2,1]))*h; T=t0+(t-t[0]); M=sol.sol(np.clip(t,0,2*np.pi)).T.reshape(-1,4,4)
   mats.append([R(T[j+1])@np.linalg.solve(M[j].T,M[j+1].T).T@R(T[j]).T for j in range(4)])
   cs=[]
   for tt in T[1:4]:
    z=[]
    for k,b,c,e,g in terms:
     if k==2:continue
     z.append(complex(b,c)*np.exp(1j*((k*omega-1)*tt-phase))+complex(e,g)*np.exp(1j*((k*omega+1)*tt+phase)))
    cs.append(z)
   coeff.append(cs)
  with (out/f'{id}.txt').open('w') as o:
   o.write(f'{p} {omega:.17g}\n')
   for mm,cc in zip(mats,coeff):
    o.write(' '.join(f'{x:.17g}' for x in np.asarray(mm).ravel())+'\n')
    o.write(' '.join(f'{x:.17g}' for z in np.asarray(cc).ravel() for x in (z.real,z.imag))+'\n')
