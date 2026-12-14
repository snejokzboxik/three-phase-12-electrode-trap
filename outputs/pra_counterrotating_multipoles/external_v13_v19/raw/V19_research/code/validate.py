import json,numpy as np
from pathlib import Path
from general import vals,features,radial
P=Path(__file__).resolve().parents[1];H=P/'provenance';D=P/'data';rng=np.random.default_rng(190621);rows=json.loads((H/'v10/protocol.json').read_text())['rows']+json.loads((H/'mixed_external/protocol.json').read_text())['rows']+json.loads((D/'new_protocol.json').read_text())['rows']+json.loads((D/'leading_protocol.json').read_text())['rows'];max_violation=-np.inf;max_rad=0;max_P=0;max_S=0;n=0
for r in rows:
 z=.92*np.sqrt(rng.random(16))*np.exp(2j*np.pi*rng.random(16));v=r['g']*(rng.normal(size=16)+1j*rng.normal(size=16))*.3;f,h,df,dh,*_=vals(r,z);_,mu,chi,inc=features(r,z);d=mu[:,None]*np.linspace(0,1,5)[None,:,None] if False else mu[:,None]*np.exp(2j*np.pi*np.arange(64)/64)[None,:];_,_,df1,dh1,*_=vals(r,z[:,None]+d);max_violation=max(max_violation,float(np.max(abs(df1)+abs(dh1)-(chi+inc)[:,None])));n+=d.size
 if radial(r):
  _,_,ce,_=features(r,(abs(z)+mu).astype(complex));max_rad=max(max_rad,float(np.max(abs(ce-chi-inc))))
 def PS(t):
  ep=np.exp(1j*t);a=np.conj(df)*h*ep**2;b=np.conj(dh)*f/ep**2;D=np.conj((df/ep+dh*ep)*v);Dt=np.conj((-1j*df/ep+1j*dh*ep)*v);return -(a-b)/(2j)-2*D,(a+b)/4+2*Dt,-a-b-2*Dt
 t=r['phase'];dt=1e-5;p,s,q=PS(t);p1,s1,_=PS(t+dt);p0,s0,_=PS(t-dt);max_P=max(max_P,float(np.max(abs((p1-p0)/(2*dt)-q))));max_S=max(max_S,float(np.max(abs((s1-s0)/(2*dt)-p))))
assert max_violation<1e-10 and max_rad<1e-10 and max_P<1e-8 and max_S<1e-8
out=dict(fields=len(rows),boundary_samples=n,max_sample_bound_violation=max_violation,max_radial_identity_abs_error=max_rad,max_P_derivative_error=max_P,max_S_derivative_error=max_S);(D/'formula_checks.json').write_text(json.dumps(out,indent=2));print(out)
