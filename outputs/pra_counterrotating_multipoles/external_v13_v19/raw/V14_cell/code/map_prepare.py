import numpy as np,sys
from scipy.integrate import solve_ivp
from numpy.polynomial.legendre import leggauss
from numpy.polynomial import Polynomial
from scipy.stats import qmc
from cell import jobs,D
S=int(sys.argv[1]);m=int(sys.argv[2]);ids=list(map(int,sys.argv[3].split(',')))
c,w=leggauss(S);c=(c+1)/2;w=w/2
A=np.empty((S,S))
for j in range(S):
 p=Polynomial([1.])
 for k in range(S):
  if j!=k:p*=Polynomial([-c[k],1])/(c[j]-c[k])
 a=p.integ();A[:,j]=a(c)-a(0)
h=2*np.pi/m
for id,g,e,phase,terms in jobs():
 if id not in ids:continue
 a=sum(a for k,a,b in terms if k==2);b=sum(b for k,a,b in terms if k==2)
 def rhs(t,x):
  z=a*np.exp(-1j*(t+phase))+b*np.exp(1j*(t+phase));M=np.array([[0,0,1,0],[0,0,0,1],[-z.real,z.imag,0,0],[z.imag,z.real,0,0]])
  return (M@x.reshape(4,4)).ravel()
 with (D/f'map_{id}_{S}_{m}.txt').open('w') as f:
  np.savetxt(f,A);np.savetxt(f,w[None]);np.savetxt(f,c[None]);
  for i in range(m):
   t=i*h;sol=solve_ivp(rhs,(t,t+h),np.eye(4).ravel(),method='DOP853',rtol=3e-13,atol=2e-15,dense_output=True)
   for cj in c:
    mat=sol.sol(t+cj*h).reshape(4,4);np.savetxt(f,mat);np.savetxt(f,np.linalg.inv(mat));E=np.exp(1j*(t+cj*h+phase));coeff=[a*E.conjugate()+b*E for k,a,b in terms if k!=2];np.savetxt(f,np.array([[x.real,x.imag] for x in coeff]))
   np.savetxt(f,sol.y[:,-1].reshape(4,4))
# independent starts, fixed before running.
if not (D/'starts_holdout.txt').exists():
 s=np.vstack([qmc.Sobol(4,scramble=True,seed=14142026+i*104729).random_base2(7) for i in range(8)]);z=.9375*np.sqrt(s[:,0])*np.exp(2j*np.pi*s[:,1]);u=np.sqrt(s[:,2])*np.exp(2j*np.pi*s[:,3]);np.savetxt(D/'starts_holdout.txt',np.c_[z.real,z.imag,u.real,u.imag],fmt='%.17g')
