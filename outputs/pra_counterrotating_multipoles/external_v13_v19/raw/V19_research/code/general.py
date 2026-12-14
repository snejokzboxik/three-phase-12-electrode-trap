import numpy as np
from scipy.ndimage import map_coordinates
from skimage.morphology import reconstruction
from radial import radial_features,prediction
MODELS=('V10','threshold_only','primitive_only','dynamic_only','V19')
def vals(r,z):
 f=np.zeros_like(z,dtype=complex);h=f.copy();df=f.copy();dh=f.copy();d2f=f.copy();d2h=f.copy()
 for k,a,b,c,d in r['terms']:
  a=complex(a,b);b=complex(c,d);p=k-1
  f+=a*z**p;h+=b*z**p;df+=p*a*z**(p-1);dh+=p*b*z**(p-1)
  if p>=2:d2f+=p*(p-1)*a*z**(p-2);d2h+=p*(p-1)*b*z**(p-2)
 return f,h,df,dh,d2f,d2h

def features(r,z):
 f,h,df,dh,d2f,d2h=vals(r,z);mu=abs(f)+abs(h);chi=abs(df)+abs(dh);a=abs(z); inc=mu*(abs(d2f)+abs(d2h))
 # Remaining Taylor terms: positive binomial sum (avoid cancellation).
 from math import comb
 for k,x,y,u,v in r['terms']:
  p=k-2
  if p<2:continue
  c=(k-1)*(abs(complex(x,y))+abs(complex(u,v)))
  # stable factorization for tail via recurrence or explicit terms
  tail=np.zeros_like(a)
  for j in range(2,p+1):tail+=comb(p,j)*a**(p-j)*mu**j
  inc+=c*tail
 return (abs(f)**2+abs(h)**2)/r['g']**2,mu,chi,inc

def starts_corrected(r,starts,correct):
 z=starts[:,0]+1j*starts[:,1];v=r['g']*np.sqrt(r['eta'])*(starts[:,2]+1j*starts[:,3]);ph=r['phase']
 if correct:
  f,h,df,dh,*_=vals(r,z);a=np.conj(df)*h*np.exp(2j*ph);b=np.conj(dh)*f*np.exp(-2j*ph);A=np.conj((df*np.exp(-1j*ph)+dh*np.exp(1j*ph))*v);At=np.conj((-1j*df*np.exp(-1j*ph)+1j*dh*np.exp(1j*ph))*v)
  z=z-(a+b)/4-2*At;v=v+(a-b)/(2j)+2*A
 return z,v

def radial(r):return sum(abs(complex(a,b))>1e-14 for k,a,b,c,d in r['terms'])<=1 and sum(abs(complex(c,d))>1e-14 for k,a,b,c,d in r['terms'])<=1

def predict(r,starts,N=401):
 if radial(r):
  a,b=radial_features(r,starts,False),radial_features(r,starts,True)
  return np.stack([prediction(a,'constant',.244),prediction(a,'constant',.27),prediction(b,'constant',.244),prediction(a,'muinc',.27,.5),prediction(b,'muinc',.27,.5)])
 x=np.linspace(-1.01,1.01,N);Z=x[None,:]+1j*x[:,None];R=abs(Z);W,mu,chi,inc=features(r,Z);geom=R+mu<1;out=[];cache={}
 for corr,theta,lam in [(False,.244,0),(False,.27,0),(True,.244,0),(False,.27,.5),(True,.27,.5)]:
  if (theta,lam) not in cache:
   inside=geom&(chi+lam*inc<=theta);seed=np.where(inside,W.max()+1,W);cache[theta,lam]=reconstruction(seed,W,method='erosion',footprint=np.ones((3,3)))
  z,v=starts_corrected(r,starts,corr);w,m,c,d=features(r,z);energy=w+abs(v)**2/r['g']**2;inds=np.array([(z.imag-x[0])/(x[1]-x[0]),(z.real-x[0])/(x[1]-x[0])]);B=map_coordinates(cache[theta,lam],inds,order=1,mode='nearest');out.append((abs(z)+m<1)&(c+lam*d<=theta)&(energy<B))
 return np.stack(out)
