import numpy as np
from pathlib import Path
P=Path(__file__).resolve().parents[1]
def monodromy(chi,r,n=256):
 chi,r=np.broadcast_arrays(chi,r); chi=chi.ravel();r=r.ravel();h=2*np.pi/n;M=np.broadcast_to(np.eye(4),(len(chi),4,4)).copy()
 def fun(t,M):
  out=np.empty_like(M); c=chi*np.cos(t);s=chi*r*np.sin(t)
  out[:,:2]=M[:,2:];out[:,2]=-c[:,None]*M[:,0]+s[:,None]*M[:,1];out[:,3]=s[:,None]*M[:,0]+c[:,None]*M[:,1];return out
 for j in range(n):
  t=j*h;k1=fun(t,M);k2=fun(t+h/2,M+h*k1/2);k3=fun(t+h/2,M+h*k2/2);k4=fun(t+h,M+h*k3);M+=h/6*(k1+2*k2+2*k3+k4)
 return M
def unstable(c,r,n=256):return np.max(np.abs(np.linalg.eigvals(monodromy(c,r,n))),axis=1)>1+2e-6
r=np.linspace(0,1,101);c=np.linspace(.05,.65,61);rr,cc=np.meshgrid(r,c,indexing='ij');a=unstable(cc,rr).reshape(rr.shape);idx=np.argmax(a,axis=1);assert (idx>0).all();lo=c[idx-1];hi=c[idx]
for _ in range(18):
 mid=(lo+hi)/2;b=unstable(mid,r);lo=np.where(b,lo,mid);hi=np.where(b,mid,hi)
crit=(lo+hi)/2
np.savetxt(P/'data/floquet_threshold.txt',np.c_[r,crit],fmt='%.12g');print('crit',crit[::10]);
rr=r[::10];c0=crit[::10];M=monodromy(c0,rr,1024);print('max multiplier at boundaries',np.max(abs(np.linalg.eigvals(M)),axis=1));print('no stable again below .65?',all(np.all(row[i:]) for row,i in zip(a,idx)))
np.savetxt(P/'data/floquet_grid.csv',np.c_[rr,c0,np.max(abs(np.linalg.eigvals(M)),axis=1)],delimiter=',',header='ellipticity,first_boundary,max_abs_multiplier_1024',comments='')
