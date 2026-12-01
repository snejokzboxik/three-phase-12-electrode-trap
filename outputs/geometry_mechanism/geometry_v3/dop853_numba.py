import numpy as np,pandas as pd,sys,time
from numba import njit,prange,set_num_threads
from scipy.integrate._ivp import dop853_coefficients as dc
from math import comb
set_num_threads(4)
A=dc.A.copy();B=dc.B.copy();C=dc.C.copy();E3=dc.E3.copy();E5=dc.E5.copy();D=dc.D.copy()
TRANS=np.zeros((15,15));
for k in range(15):
 for j in range(k+1):TRANS[k,j]=comb(k,j)/comb(14,j)
@njit(inline='always')
def force(z,t,k,p,c,isD):
 z2=z*z;z3=z2*z;z4=z2*z2;ss=np.sin(t);cc=np.cos(t)
 if isD:
  z6=z3*z3;z12=z6*z6;a=42*p[3]*ss+0j
  for j in range(2,-1,-1):a=a*z12+(6+12*j)*p[j]*ss
  return -k*(a*z4*z).conjugate()
 a=0j
 for j in range(10,-1,-1):a=a*z4+(4*(j+1))*(p[j]*ss+1j*c[j]*cc)
 return -k*(a*z3).conjugate()
@njit
def first_bern(b,lo,hi,depth):
 # -1: proven negative; -2: unresolved tangent; otherwise first positive interval
 if np.max(b)<0:return -1.
 if b[0]>=0:return lo
 if depth==0:
  return hi if b[-1]>=0 else -2.
 l=np.empty(15);r=np.empty(15);tmp=b.copy();l[0]=tmp[0];r[-1]=tmp[-1]
 for j in range(1,15):
  for k in range(15-j):tmp[k]=.5*(tmp[k]+tmp[k+1])
  l[j]=tmp[0];r[14-j]=tmp[14-j]
 mid=.5*(lo+hi);x=first_bern(l,lo,mid,depth-1)
 if x!=-1:return x
 return first_bern(r,mid,hi,depth-1)
@njit
def dense_event(z,v,zz,vv,t,h,Kz,Kv,k,p,c,isD):
 for s in range(13,16):
  x=z;y=v
  for j in range(s):x+=h*A[s,j]*Kz[j];y+=h*A[s,j]*Kv[j]
  Kz[s]=y;Kv[s]=force(x,t+h*C[s],k,p,c,isD)
 F=np.empty(7,np.complex128);F[0]=zz-z;F[1]=h*v-F[0];F[2]=2*F[0]-h*(v+vv)
 for i in range(4):
  a=0j
  for j in range(16):a+=D[i,j]*Kz[j]
  F[i+3]=h*a
 q=np.zeros(8,np.complex128)
 for i in range(7):
  q[0]+=F[6-i]
  if i%2==0:
   for j in range(7,0,-1):q[j]=q[j-1]
   q[0]=0j
  else:
   for j in range(7,0,-1):q[j]-=q[j-1]
 q[0]+=z
 g=np.zeros(15);g[0]=-1
 for i in range(8):
  for j in range(8):g[i+j]+=(q[i]*q[j].conjugate()).real
 bb=TRANS@g
 return first_bern(bb,0.,1.,25)
@njit(parallel=True,cache=False)
def run(starts,coeff,cap,rtol,atol):
 out=np.zeros((len(starts),6));k=coeff[0];p=coeff[1:12];c=coeff[12:23];isD=coeff[24]>0;vscale=coeff[23];T=2*np.pi*1000;H=2*np.pi/cap
 bound=0.
 for j in range(11 if not isD else 4):bound+=k*(4*(j+1) if not isD else 6+12*j)*(abs(p[j])+abs(c[j]))
 for i in prange(len(starts)):
  z=complex(starts[i,0],starts[i,1]);v=complex(starts[i,2],starts[i,3])*vscale;t=0.;h=H;f=force(z,t,k,p,c,isD);n=0;rejected=0;dense=0;st=0;ex=-1.;Kz=np.empty(16,np.complex128);Kv=np.empty(16,np.complex128)
  while t<T-1e-11:
   h=min(h,T-t,H)
   if h<1e-11 or not np.isfinite(abs(z)+abs(v)) or n>1000000:st=2;break
   Kz[0]=v;Kv[0]=f
   for s in range(1,12):
    x=z;y=v
    for j in range(s):x+=h*A[s,j]*Kz[j];y+=h*A[s,j]*Kv[j]
    Kz[s]=y;Kv[s]=force(x,t+h*C[s],k,p,c,isD)
   zz=z;vv=v
   for j in range(12):zz+=h*B[j]*Kz[j];vv+=h*B[j]*Kv[j]
   ff=force(zz,t+h,k,p,c,isD);Kz[12]=vv;Kv[12]=ff
   e5z=0j;e5v=0j;e3z=0j;e3v=0j
   for j in range(13):e5z+=E5[j]*Kz[j];e5v+=E5[j]*Kv[j];e3z+=E3[j]*Kz[j];e3v+=E3[j]*Kv[j]
   s0=atol+rtol*max(abs(z.real),abs(zz.real));s1=atol+rtol*max(abs(z.imag),abs(zz.imag));s2=atol+rtol*max(abs(v.real),abs(vv.real));s3=atol+rtol*max(abs(v.imag),abs(vv.imag))
   e5=(e5z.real/s0)**2+(e5z.imag/s1)**2+(e5v.real/s2)**2+(e5v.imag/s3)**2;e3=(e3z.real/s0)**2+(e3z.imag/s1)**2+(e3v.real/s2)**2+(e3v.imag/s3)**2
   err=abs(h)*e5/np.sqrt((e5+.01*e3)*4) if e5+e3>0 else 0.
   fac=min(5.,max(.2,.9*max(err,1e-30)**(-.125)))
   if not np.isfinite(err):st=2;break
   if err>1:rejected+=1;h*=min(1.,fac);continue
   n+=1
   if abs(zz)>=1 or abs(z)+h*abs(v)+.5*h*h*bound>=1-1e-10:
    dense+=1;theta=dense_event(z,v,zz,vv,t,h,Kz,Kv,k,p,c,isD)
    if theta==-2:st=2;break
    if theta>=0:st=1;ex=(t+h*theta)/(2*np.pi);break
   z=zz;v=vv;f=ff;t+=h;h*=fac
  out[i,0]=st;out[i,1]=ex;out[i,2]=n;out[i,3]=rejected;out[i,4]=dense;out[i,5]=t/(2*np.pi)
 return out
if __name__=='__main__':
 cap=int(sys.argv[1]);ids=list(map(int,sys.argv[2:]));co=np.load('control_coeff.npy');s=pd.read_csv('starts.csv').values[:1024];rows=[];t=time.time()
 for i in ids:
  a=run(s,co[i],cap,2e-10,2e-12);d=pd.DataFrame(a,columns=['status','exit_rf','accepted_steps','rejected_steps','dense_checks','last_completed_RF']);d.insert(0,'id',np.arange(len(d)));d.insert(0,'case',i);rows.append(d);print(i,d.status.value_counts().to_dict(),time.time()-t,flush=True)
 pd.concat(rows).to_csv(f'dop_{cap}_{ids[0]}_{ids[-1]}.csv',index=False)
