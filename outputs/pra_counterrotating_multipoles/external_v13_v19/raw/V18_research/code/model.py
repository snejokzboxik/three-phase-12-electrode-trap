import numpy as np
from scipy.optimize import brentq
CHI=.244

def functions(r,z):
 f=np.zeros_like(z,dtype=complex);h=f.copy();df=f.copy();dh=f.copy()
 for k,a,b,c,d in r['terms']:
  a=complex(a,b);b=complex(c,d);f+=a*z**(k-1);h+=b*z**(k-1);df+=(k-1)*a*z**(k-2);dh+=(k-1)*b*z**(k-2)
 return f,h,df,dh

def radial_features(r,starts,correct=False):
 z=starts[:,0]+1j*starts[:,1];v=r['g']*np.sqrt(r['eta'])*(starts[:,2]+1j*starts[:,3]); g=r['g']; ph=r['phase']; f,h,df,dh=functions(r,z)
 if correct:
  # V17 oscillatory primitive P, Vslow=V-P; second primitive of Q, Zslow=Z-S.
  a=np.conj(df)*h*np.exp(2j*ph); b=np.conj(dh)*f*np.exp(-2j*ph)
  A=np.conj((df*np.exp(-1j*ph)+dh*np.exp(1j*ph))*v)
  At=np.conj((-1j*df*np.exp(-1j*ph)+1j*dh*np.exp(1j*ph))*v)
  P=-(a-b)/(2j)-2*A; S=(a+b)/4+2*At
  z=z-S;v=v-P;f,h,df,dh=functions(r,z)
 rho=abs(z); H=(abs(v)**2+abs(f)**2+abs(h)**2)/g**2; L2=(np.imag(np.conj(z)*v)/g)**2
 # all radial modes: abs(f), abs(h), abs(df), abs(dh) independent of angle
 terms=np.array([[k,abs(complex(a,b)),abs(complex(c,d))] for k,a,b,c,d in r['terms']]);k=terms[:,0].astype(int); m=terms[:,1]+terms[:,2]; w=(terms[:,1]**2+terms[:,2]**2)/g**2
 def W(x):return np.sum(w*x[...,None]**(2*k-2),axis=-1)
 def mu(x):return np.sum(m*x[...,None]**(k-1),axis=-1)
 def chi(x):return np.sum(m*(k-1)*x[...,None]**(k-2),axis=-1)
 am=brentq(lambda x:x+mu(np.array(x))-1,0,1)
 # outer turning point if within aperture, bracket from initial point; roundoff at initial root allowed
 lo=np.minimum(rho,1.);hi=np.ones(len(z));
 for _ in range(40):
  mid=(lo+hi)/2; allowed=W(mid)+L2/np.maximum(mid,1e-14)**2<=H;lo=np.where(allowed,mid,lo);hi=np.where(allowed,hi,mid)
 rt=(lo+hi)/2; geo=(rho<am)&(H<W(np.array(am))+L2/am**2)
 # dynamic excursion based on one-radian secular displacement bounded by sqrt(H)*g
 c0=chi(rt); cm=chi(rt+mu(rt)); cv=chi(rt+g*np.sqrt(H)); cb=chi(rt+mu(rt)+g*np.sqrt(H)); ct=chi(rt+mu(rt)+np.sqrt(L2)*g/np.maximum(rt,1e-14));
 return dict(geo=geo,chi=c0,muinc=cm-c0,vinc=cv-c0,bothinc=cb-c0,taninc=ct-c0,rt=rt,H=H)

def prediction(a,variant,theta=.244,lam=0):
 score=a['chi'] if variant=='constant' else a['chi']+lam*a[variant]
 return a['geo']&(score<=theta)
