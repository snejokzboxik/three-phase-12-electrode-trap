import numpy as np,pandas as pd,sys,time
from numba import njit,prange,set_num_threads
set_num_threads(4)
@njit(inline='always')
def deriv(z,p,c):
 # returns polynomial derivatives, complex C coefficients = i*c
 z2=z*z; z3=z2*z; z4=z2*z2
 pp=0j;cc=0j;pp2=0j;cc2=0j
 for j in range(10,-1,-1):
  n=4*(j+1);pp=pp*z4+n*p[j];cc=cc*z4+1j*n*c[j];pp2=pp2*z4+n*(n-1)*p[j];cc2=cc2*z4+1j*n*(n-1)*c[j]
 return pp*z3,cc*z3,pp2*z2,cc2*z2
@njit(inline='always')
def acc(z,k,p,c):
 pp,cc,pp2,cc2=deriv(z,p,c)
 return -k*k/2*(pp*pp2.conjugate()+cc*cc2.conjugate())
@njit(inline='always')
def energy(z,v,k,p,c):
 pp,cc,_,_=deriv(z,p,c);return .5*abs(v)**2+k*k/4*(abs(pp)**2+abs(cc)**2)
@njit(inline='always')
def inv(b,a):return (b-a*b.conjugate())/(1-abs(a)**2)
@njit(parallel=True,cache=True)
def solve(starts,coeff,h,mode,limit):
 n=len(starts);out=np.zeros((n,16));k=coeff[0];p=coeff[1:12];c=coeff[12:23];T=2*np.pi*1000;ns=int(np.ceil(T/h));h=T/ns
 # micromotion bound for disk; exact triangle inequality
 bound=0.
 for j in range(11):bound+=k*4*(j+1)*(abs(p[j])+abs(c[j]))
 for i in prange(n):
  a=starts[i];z0=a[0]+1j*a[1];v0=a[2]+1j*a[3];z=z0;v=v0;cond=1.;res=0.;fail=0
  if mode==3:
   for it in range(20):
    pp,cc,pp2,cc2=deriv(z,p,c);res=abs(z+k*cc.conjugate()-z0); aa=k*cc2.conjugate()
    if abs(aa)>=.99:fail=1;break
    if res<1e-13:break
    z-=inv(z+k*cc.conjugate()-z0,aa)
   pp,cc,pp2,cc2=deriv(z,p,c);aa=k*cc2.conjugate();res=abs(z+k*cc.conjugate()-z0)
   if abs(aa)>=.99 or res>1e-11 or abs(z)>=1:fail=1
   if not fail:v=inv(v0-k*pp.conjugate(),aa);cond=(1+abs(aa))/(1-abs(aa))
  e0=energy(z,v,k,p,c);out[i,0]=z.real;out[i,1]=z.imag;out[i,2]=v.real;out[i,3]=v.imag;out[i,4]=e0;out[i,5]=cond;out[i,6]=res;out[i,7]=abs(z-z0);out[i,8]=abs(v-v0)
  ec=-1.;er=-1.;extended=0.;drift=0.;maxr=abs(z);maxrec=abs(z0);status=fail*2
  if not fail:
   f=acc(z,k,p,c)
   for j in range(ns):
    # velocity Verlet; exact horizon. Hermite interpolation for near-boundary event checks.
    zz=z+h*v+.5*h*h*f;ff=acc(zz,k,p,c);vv=v+.5*h*(f+ff);maxr=max(maxr,abs(zz));drift=max(drift,abs(energy(zz,vv,k,p,c)-e0)/max(e0,1e-30))
    # bound position along step by max endpoints + h*max speed; reconstruction only inside disk
    if ec>=0 or max(abs(z),abs(zz))+h*max(abs(v),abs(vv))+bound>=1:
     for jj in range(1,9):
      u=jj/8.;x=(2*u**3-3*u*u+1)*z+(u**3-2*u*u+u)*h*v+(-2*u**3+3*u*u)*zz+(u**3-u*u)*h*vv;t=(j+u)*h
      if abs(x)>=1 and ec<0:ec=t/(2*np.pi)
      if abs(x)>limit:status=4;break
      if abs(x)>=1 and er<0:extended=1.
      if er<0:
       pp,cc,_,_=deriv(x,p,c);rec=x+k*(cc*np.cos(t)+pp*np.sin(t)).conjugate();maxrec=max(maxrec,abs(rec))
       if abs(rec)>=1:er=t/(2*np.pi)
    z=zz;v=vv;f=ff
    if (ec>=0 and er>=0) or status==4:break
    if not np.isfinite(abs(z)):status=3;break
  # reconstructed outcome unknown when center crosses before reconstructed crossing
  out[i,9]=ec;out[i,10]=er;out[i,11]=drift;out[i,12]=maxr;out[i,13]=maxrec;out[i,14]=status;out[i,15]=extended
 return out
if __name__=='__main__':
 starts=pd.read_csv('starts.csv').values[:1024];coeff=np.load('coeff.npy');h=float(sys.argv[1]);cases=pd.read_csv('cases.csv');ids=list(map(int,sys.argv[2:]));t=time.time();rows=[]
 for i in ids:
  for mode in [2,3]:
   label=cases.iloc[i].label;ae=float(label.split('g')[-1]) if 'g' in label else 1.5;limit=1+(2-ae)/16; a=solve(starts,coeff[i],h,mode,limit);d=pd.DataFrame(a,columns='X Y VX VY energy cond residual dx dv center_exit_rf rec_exit_rf energy_rel_max max_r max_rec status extension_used'.split());d.insert(0,'id',np.arange(len(d)));d.insert(0,'model',mode);d.insert(0,'case',i);rows.append(d)
  print(i,'elapsed',time.time()-t,flush=True)
 pd.concat(rows).to_csv(f'avg_h{h}_{ids[0]}_{ids[-1]}.csv',index=False)
