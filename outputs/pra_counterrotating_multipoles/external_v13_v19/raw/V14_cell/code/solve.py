import numpy as np, pathlib, sys, time
from numba import njit,prange,set_num_threads
from cell import jobs,D
set_num_threads(4)
@njit
def interp(grid,x,y,xmin,dx):
 i=int(np.floor((x-xmin)/dx));j=int(np.floor((y-xmin)/dx));
 if i<0 or j<0 or i>=grid.shape[0]-1 or j>=grid.shape[1]-1:return np.zeros(grid.shape[2]),False
 a=(x-xmin)/dx-i;b=(y-xmin)/dx-j
 if min(grid[i,j,-1],grid[i+1,j,-1],grid[i,j+1,-1],grid[i+1,j+1,-1])<.5:return np.zeros(grid.shape[2]),False
 q=(1-a)*(1-b)*grid[i,j]+a*(1-b)*grid[i+1,j]+(1-a)*b*grid[i,j+1]+a*b*grid[i+1,j+1]
 return q,True
@njit
def force(q,u,v,mode):
 fx,fy=q[0],q[1]
 if mode==0:return fx,fy
 a,b,c=q[4],q[5],q[6];B=q[7];ax,ay,bx,by,cx,cy=q[8:14]
 # Christoffel symbols of the first kind; gyro from d_i A_j-d_j A_i.
 f=fx+B*v-(.5*ax*u*u+ay*u*v+(by-.5*cx)*v*v)
 g=fy-B*u-((bx-.5*ay)*u*u+cx*u*v+.5*cy*v*v)
 det=a*c-b*b
 return (c*f-b*g)/det,(a*g-b*f)/det
@njit
def rhs(s,grid,xmin,dx,mode):
 q,ok=interp(grid,s[0],s[1],xmin,dx)
 if not ok:return np.zeros(4),False
 a,b=force(q,s[2],s[3],mode);return np.array([s[2],s[3],a,b]),True
@njit(parallel=True)
def solve(grid,xmin,dx,starts,lab,steps,periods,mode):
 N=len(starts);out=np.empty((N,5));dt=2*np.pi/steps
 for i in prange(N):
  x,y=starts[i,0],starts[i,1];lx,ly,lu,lv=lab[i];s=np.zeros(4);status=1;time=periods;maxenv=0.;maxrho=1.
  if lx*lx+ly*ly>=1:out[i]=np.array([2,0.,0.,1.,0.]);continue
  ok=True;err=0.
  for k in range(60):
   q,ok=interp(grid,x,y,xmin,dx)
   if not ok:break
   ex=lx-x-q[14];ey=ly-y-q[15];err=max(abs(ex),abs(ey));x+=.65*ex;y+=.65*ey
   if err<1e-10:break
  if not ok or err>=1e-8:out[i]=np.array([3,0.,0.,1.,err]);continue
  q,ok=interp(grid,x,y,xmin,dx)
  if not ok:out[i]=np.array([3,0.,0.,1.,err]);continue
  a,b,c,d=q[18],q[20],q[19],q[21];det=a*d-b*c;u=lu-q[16];v=lv-q[17]
  if abs(det)<1e-6:out[i]=np.array([3,0.,0.,1.,err]);continue
  s[0]=x;s[1]=y;s[2]=(d*u-b*v)/det;s[3]=(-c*u+a*v)/det
  for l in range(periods*steps+1):
   q,ok=interp(grid,s[0],s[1],xmin,dx)
   if not ok:status=3;time=l/steps;break
   maxenv=max(maxenv,q[2]);maxrho=max(maxrho,q[3]);
   if q[2]>=1:status=0;time=l/steps;break
   if l==periods*steps:break
   k1,ok=rhs(s,grid,xmin,dx,mode)
   if not ok:status=3;time=l/steps;break
   k2,ok=rhs(s+dt/2*k1,grid,xmin,dx,mode)
   if not ok:status=3;time=l/steps;break
   k3,ok=rhs(s+dt/2*k2,grid,xmin,dx,mode)
   if not ok:status=3;time=l/steps;break
   k4,ok=rhs(s+dt*k3,grid,xmin,dx,mode)
   if not ok:status=3;time=l/steps;break
   s+=dt/6*(k1+2*k2+2*k3+k4)
  out[i]=np.array([status,time,maxenv,maxrho,err])
 return out

def main():
 ids=list(map(int,sys.argv[1].split(',')));Ngrid=int(sys.argv[2]);K=int(sys.argv[3]);N=int(sys.argv[4]);steps=int(sys.argv[5]);offset=int(sys.argv[6]) if len(sys.argv)>6 else 0
 starts=np.loadtxt(D/'starts_focus.txt')[offset:offset+N]
 for id,g,eta,phase,terms in jobs():
  if id not in ids:continue
  z=starts[:,0]+1j*starts[:,1];v=g*np.sqrt(eta)*(starts[:,2]+1j*starts[:,3]);e=np.exp(1j*phase);f=np.zeros(N,complex);df=f.copy();dt=f.copy()
  for k,a,b in terms:
   a=a*e.conjugate();b=b*e;f+=(a+b)*z**(k-1);df+=(k-1)*(a+b)*z**(k-2);dt+=1j*(b-a)*z**(k-1)
  zz=z+f.conjugate();vv=v+(df*v+dt).conjugate();lab=np.column_stack([zz.real,zz.imag,vv.real,vv.imag]);arr=np.load(D/f'cell_{id}_{Ngrid}_{K}.npz');axis=arr['axis'];grid=arr['grid']
  for mode in [0,1]:
   t=time.monotonic();out=solve(grid,axis[0],axis[1]-axis[0],starts,lab,steps,1000,mode);np.savetxt(D/f'out_{id}_{Ngrid}_{K}_{N}_{offset}_{steps}_{mode}.csv',np.column_stack([np.arange(offset,offset+N),out]),delimiter=',',header='id,status,exit_rf,max_env,max_cell_multiplier,inverse_error',comments='');print(id,mode,np.bincount(out[:,0].astype(int),minlength=4),time.monotonic()-t,flush=True)
if __name__=='__main__':main()
