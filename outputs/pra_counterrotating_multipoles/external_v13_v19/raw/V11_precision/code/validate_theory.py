"""Independent Fourier projection of the two-scale recurrence. No RF fitting."""
import numpy as np, json
from pathlib import Path
from scipy.integrate import solve_ivp
P=Path(__file__).resolve().parents[1];rng=np.random.default_rng(11612);t=np.arange(128)*2*np.pi/128;w=np.exp(1j*t)
def eval_(z,f,h):
 return [np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(c,j)) for c in [f,h] for j in range(4)]
def funcs(z,v,f,h):
 F,F1,F2,F3,G,G1,G2,G3=eval_(z,f,h);a2=-np.conj(F1*np.conj(F)+G1*np.conj(G));a3=2j*(abs(F1)**2-abs(G1)**2)*v
 c1=np.conj(F)*w+np.conj(G)/w
 c2=2j*np.conj(F1*v)*w-2j*np.conj(G1*v)/w+.25*np.conj(F1)*G*w*w+.25*np.conj(G1)*F/w**2
 pp=.25*abs(G1)**2*np.conj(F)+.5*(2*np.conj(F2)*F*G+np.conj(G2)*G*G)-3*np.conj(F2*v*v+F1*a2)
 mm=.25*abs(F1)**2*np.conj(G)+.5*(2*np.conj(G2)*F*G+np.conj(F2)*F*F)-3*np.conj(G2*v*v+G1*a2)
 p2=.25j*(np.conj(F2*v)*G+3*np.conj(F1)*G1*v);m2=-.25j*(np.conj(G2*v)*F+3*np.conj(G1)*F1*v)
 p3=(.25*np.conj(F1)*G1*np.conj(F)+.5*np.conj(F2)*G*G)/9;m3=(.25*np.conj(G1)*F1*np.conj(G)+.5*np.conj(G2)*F*F)/9
 c3=pp*w+mm/w+p2*w**2+m2/w**2+p3*w**3+m3/w**3
 a4=-np.conj(F1)*np.conj(pp)-np.conj(G1)*np.conj(mm)-.25*(np.conj(F2)*G*F1*np.conj(G)+np.conj(G2)*F*G1*np.conj(F))-.5*(np.conj(F3)*F*F*G+np.conj(G3)*F*G*G)
 return c1,c2,c3,a2,a3,a4
freq=np.fft.fftfreq(len(t),1/len(t));diff=lambda x,k:np.fft.ifft((1j*freq)**k*np.fft.fft(x))
errors=[]
for i in range(100):
 f=(rng.normal(size=7)+1j*rng.normal(size=7))*.03;h=(rng.normal(size=7)+1j*rng.normal(size=7))*.03;f[0]=h[0]=0;z=.7*np.sqrt(rng.random())*np.exp(2j*np.pi*rng.random());v=.1*(rng.normal()+1j*rng.normal());c1,c2,c3,a2,a3,a4=funcs(z,v,f,h);F,F1,F2,F3,G,G1,G2,G3=eval_(z,f,h)
 A1=-np.conj(F1/w+G1*w);A2=-np.conj(F2/w+G2*w);A3=-np.conj(F3/w+G3*w)
 # recurrence derivatives along L0=(v,a2), including slow acceleration in second derivative
 d1=np.conj((F1/w+G1*w)*v);d11=np.conj((F2/w+G2*w)*v*v+(F1/w+G1*w)*a2)
 eps=1e-5;L2=(funcs(z+eps*v,v+eps*a2,f,h)[1]-funcs(z-eps*v,v-eps*a2,f,h)[1])/(2*eps)
 R2=A1*np.conj(c1);R3=A1*np.conj(c2)+.5*A2*np.conj(c1)**2;R4=A1*np.conj(c3)+A2*np.conj(c1)*np.conj(c2)+A3*np.conj(c1)**3/6
 errors.append([abs(R2.mean()-a2),abs(R3.mean()-a3),abs(R4.mean()-a4),np.max(abs(diff(c2,2)-(R2-a2-2*diff(d1,1)))),np.max(abs(diff(c3,2)-(R3-a3-2*diff(L2,1)-d11)))])
# independent rotating quadrupole exact low frequencies and standing Floquet frequency (near zero)
quad=[]
for g in [.01,.025,.05,.1,.15,.2,.23]:
 ex=np.array([.5-np.sqrt(.25-g),.5-np.sqrt(.25+g)]);l2=np.array([g,-g]);l3=g*g+np.array([1,-1])*np.sqrt(g*g+g**4);l4=g*g+np.array([1,-1])*np.sqrt(g*g+4*g**4)
 # standing case: field amplitude chi=g, x''=-g cos(t)x; eigenphase
 def rhs(t,y):
  M=y.reshape(2,2);return (np.array([[0,1],[-g*np.cos(t),0]])@M).ravel()
 M=solve_ivp(rhs,[0,2*np.pi],np.eye(2).ravel(),rtol=1e-12,atol=1e-14).y[:,-1].reshape(2,2);omega=np.arccos(np.clip(np.trace(M)/2,-1,1))/(2*np.pi)
 quad.append(dict(g=g,rot_exact_plus=ex[0],rot_exact_minus=ex[1],rot_O2_max_error=max(abs(l2-ex)),rot_O3_max_error=max(abs(l3-ex)),rot_O4_max_error=max(abs(l4-ex)),standing_exact=omega,standing_O2=g/np.sqrt(2),standing_O4=np.sqrt(g*g/2+25*g**4/32)))
import pandas as pd
pd.DataFrame(quad).to_csv(P/'data/quadrupole_frequency.csv',index=False)
result=dict(points=100,max_residuals=dict(zip(['a2_mean','a3_mean','a4_mean','xi2_equation','xi3_equation'],np.max(errors,axis=0).tolist())),qualification='Fourier identities and finite difference directional derivative test; not a rigorous averaging remainder bound.')
(P/'data/theory_validation.json').write_text(json.dumps(result,indent=2));print(result);print(pd.DataFrame(quad).to_string(index=False))
