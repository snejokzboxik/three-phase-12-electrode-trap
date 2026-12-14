import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre
G=4*.541339569943*.009546882869
CHI=.244
RHO=.9375
GRID=np.arange(16)/10
X,W=roots_legendre(256)
def aperture(p,n,g,b):
 return brentq(lambda a:a+g*(a**(p-1)+b*a**(n-1))-1,0,1,xtol=1e-14)
def potential(r,p,n,b):return r**(2*p-2)+b*b*r**(2*n-2)
def measure(p,n,g,b,eta,rho=RHO,correct=True):
 a=aperture(p,n,g,b) if correct else 1.
 rmax=min(rho,a);r=rmax*np.sqrt((X+1)/2)
 d=np.clip((potential(a,p,n,b)-potential(r,p,n,b))/eta,0,1);k=(r/a)**2
 t=np.arcsin(np.sqrt(np.clip((1-d)/k,0,1)))
 f=(2/np.pi)*(d/np.sqrt(1-k)*np.arctan2(np.sqrt(1-k)*np.sin(t),np.cos(t))+np.pi/2-t)
 return float(np.sum(W*f)/2*(rmax/rho)**2)
def classify(st,p,n,g,b,correct):
 a=aperture(p,n,g,b) if correct else 1.; x,y,u,v=st.T;r=np.hypot(x,y);ur=(x*u+y*v)/r;ut=(x*v-y*u)/r
 return (r<a)&(potential(a,p,n,b)-potential(r,p,n,b)>ur**2+(1-r*r/(a*a))*ut**2)
def rules(p,n,g,eta,rho=RHO):
 cap=(CHI/g-(p-1))/(n-1);indices=np.flatnonzero(GRID<=cap+1e-12);feasible=bool(len(indices));old=int(indices[-1]) if feasible else 0
 sat=np.sqrt(max(0,(eta-1+rho**(2*p-2))/(1-rho**(2*n-2))))
 new=min(old,int(np.ceil(10*sat-1e-12)))
 vals=np.array([measure(p,n,g,b,eta,rho) for b in GRID[:old+1]])
 micro=int(np.flatnonzero(vals>=vals.max()-1e-10)[0])
 return old,new,micro,cap,sat,feasible

def adiabatic_radius(p,n,g,b):
 f=lambda r:g*((p-1)*r**(p-2)+b*(n-1)*r**(n-2))-CHI
 if f(0)>0:return 0.
 if f(1)<=0:return 1.
 return brentq(f,0,1,xtol=1e-14)
def combined_radius(p,n,g,b):return min(aperture(p,n,g,b),adiabatic_radius(p,n,g,b))
def measure_at(a,p,n,b,eta,rho=RHO):
 if a<=0:return 0.
 rmax=min(rho,a);r=rmax*np.sqrt((X+1)/2)
 d=np.clip((potential(a,p,n,b)-potential(r,p,n,b))/eta,0,1);k=(r/a)**2
 t=np.arcsin(np.sqrt(np.clip((1-d)/k,0,1)))
 f=(2/np.pi)*(d/np.sqrt(1-k)*np.arctan2(np.sqrt(1-k)*np.sin(t),np.cos(t))+np.pi/2-t)
 return float(np.sum(W*f)/2*(rmax/rho)**2)
def classify_at(st,a,p,n,b):
 if a<=0:return np.zeros(len(st),dtype=bool)
 x,y,u,v=st.T;r=np.hypot(x,y);ur=(x*u+y*v)/r;ut=(x*v-y*u)/r
 return (r<a)&(potential(a,p,n,b)-potential(r,p,n,b)>ur**2+(1-r*r/(a*a))*ut**2)
def local_rule(p,n,g,eta,rho=RHO):
 vals=np.array([measure_at(combined_radius(p,n,g,b),p,n,b,eta,rho) for b in GRID]);return int(np.flatnonzero(vals>=vals.max()-1e-10)[0])
