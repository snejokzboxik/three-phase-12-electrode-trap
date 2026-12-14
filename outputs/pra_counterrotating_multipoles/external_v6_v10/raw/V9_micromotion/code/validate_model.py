from model import *
from scipy.integrate import quad
from pathlib import Path
import pandas as pd,json
D=Path(__file__).resolve().parents[1]/'data'
# Independent adaptive quadrature; no use of Gauss-Legendre nodes.
def independent(a,p,n,b,eta,rho):
 if a<=0:return 0.
 def integrand(r):
  k=(r/a)**2;d=(potential(a,p,n,b)-potential(r,p,n,b))/eta
  if d<=0:return 0.
  if d>=1:f=1.
  elif d<=1-k:f=d/np.sqrt(1-k)
  else:
   theta=np.arcsin(np.sqrt((1-d)/k));f=2/np.pi*(d/np.sqrt(1-k)*np.arctan(np.sqrt(1-k)*np.tan(theta))+np.pi/2-theta)
  return 2*r*f/rho**2
 return quad(integrand,0,min(rho,a),epsabs=5e-10,epsrel=5e-10,limit=250)[0]
rng=np.random.default_rng(20261206);max_quad=0;max_root=0;max_envelope=0;max_jac=0;max_derivative=0
cases=[]
for k in range(80):
 p=int(rng.integers(2,8));n=int(rng.integers(p+1,15));g=float(rng.choice([.5,1,2])*G);b=float(rng.uniform(0,1.5));eta=float(rng.uniform(.15,2));rho=float(rng.uniform(.8,.99));a=aperture(p,n,g,b);ac=adiabatic_radius(p,n,g,b);rr=combined_radius(p,n,g,b)
 max_root=max(max_root,abs(a+g*(a**(p-1)+b*a**(n-1))-1))
 for ar in [1.,a,rr]:
  err=abs(measure_at(ar,p,n,b,eta,rho)-independent(ar,p,n,b,eta,rho));max_quad=max(max_quad,err);cases.append(dict(p=p,n=n,g=g,b=b,eta=eta,rho=rho,a=ar,gauss=measure_at(ar,p,n,b,eta,rho),adaptive=independent(ar,p,n,b,eta,rho),abs_pp=100*err))
 r=float(rng.uniform(0,1));th=rng.uniform(0,2*np.pi,1000);t=rng.uniform(0,2*np.pi,1000);z=r*np.exp(1j*th);A=-g*np.conj(1j*np.exp(-1j*t)*z**(p-1)-1j*b*np.exp(1j*t)*z**(n-1));B=g*(r**(p-1)+b*r**(n-1));assert np.all(abs(A)<=B+1e-14);ae=-g*np.conj(1j*np.exp(-1j*np.pi/2)*r**(p-1)-1j*b*np.exp(1j*np.pi/2)*r**(n-1));max_envelope=max(max_envelope,abs(abs(r-ae)-(r+B)))
 J=-g*np.conj(1j*(p-1)*np.exp(-1j*t)*z**(p-2)-1j*b*(n-1)*np.exp(1j*t)*z**(n-2));bound=g*((p-1)*r**(p-2)+b*(n-1)*r**(n-2));assert np.all(abs(J)<=bound+1e-14);je=-g*np.conj(1j*(p-1)*np.exp(-1j*np.pi/2)*r**(p-2)-1j*b*(n-1)*np.exp(1j*np.pi/2)*r**(n-2));max_jac=max(max_jac,abs(abs(je)-bound))
 da=-g*a**(n-1)/(1+g*((p-1)*a**(p-2)+b*(n-1)*a**(n-2)));eps=1e-5;da_fd=(aperture(p,n,g,b+eps)-aperture(p,n,g,b-eps))/(2*eps);max_derivative=max(max_derivative,abs(da-da_fd))
assert max_root<1e-12 and max_envelope<1e-12 and max_jac<1e-12 and max_derivative<1e-8 and max_quad<1e-4
pd.DataFrame(cases).to_csv(D/'quadrature_check.csv',index=False);out=dict(random_cases=80,quadrature_checks=240,max_quad_difference_pp=100*max_quad,max_root_residual=max_root,max_envelope_equality_error=max_envelope,max_jac_equality_error=max_jac,max_derivative_error=max_derivative,pass_=True);(D/'unit_validation.json').write_text(json.dumps(out,indent=2));print(out)
