"""Exact first homological equation for rotating leading quadrupole, not RF retention solver."""
import itertools, math
import numpy as np
import pandas as pd
from pathlib import Path
r=Path(__file__).resolve().parents[1]/'data';starts=np.loadtxt(r/'starts_focus.txt'); out=[]; values=[]
for line in (r/'jobs_focus.txt').read_text().splitlines():
 q=line.split(); id=int(q[0]);
 if id not in [3,5,131]:continue
 g,eta,phase=map(float,q[1:4]); terms=np.array(q[5:],float).reshape(-1,5); n=int(terms[1,0]); a=complex(*terms[0,1:3])*np.exp(-1j*phase); b=complex(*terms[1,3:5])*np.exp(1j*phase); omega=.5; sigma=1+n/2
 A=np.array([[0,omega,1,0],[-omega,0,0,1],[-a.real,a.imag,0,omega],[a.imag,a.real,-omega,0]])
 lam,T=np.linalg.eig(A); inv=np.linalg.inv(T); c=T[0]+1j*T[1]; al=np.array([v for v in itertools.product(range(n+1),repeat=4) if sum(v)==n]); co=np.array([b/n*math.factorial(n)/math.prod(math.factorial(int(k)) for k in m)*np.prod(c**m) for m in al]); den=1j*sigma+al@lam; sco=-co/den
 # use original physically matched laboratory initial states at t=0 (same as scan.cpp)
 z=starts[:,0]+1j*starts[:,1]; v=g*np.sqrt(eta)*(starts[:,2]+1j*starts[:,3]); d=a*z+b*z**(n-1); dd=a+(n-1)*b*z**(n-2); dt=1j*(b*z**(n-1)-a*z); zz=z+np.conj(d); vv=v+np.conj(dd*v+dt); X=np.stack([zz.real,zz.imag,vv.real,vv.imag],axis=1); Y=X@inv.T
 mon=np.prod(Y[:,None,:]**al[None,:,:],axis=2); S=mon@sco; V=mon@co; gradY=[]
 for j in range(4):
  idx=al[:,j]>0; alj=al[idx].copy();alj[:,j]-=1;gradY.append(np.prod(Y[:,None,:]**alj[None,:,:],axis=2)@(sco[idx]*al[idx,j]))
 grad=np.stack(gradY,axis=1)@inv; res=1j*sigma*S+np.einsum('ij,ij->i',grad,X@A.T)+V; direct=b/n*zz**n
 # avg second-order bracket for formal normal form: H2 = Re{S,conj(V)}/4.
 dV=b*zz**(n-1); H2=-.25*np.real(grad[:,2]*np.conj(dV)+grad[:,3]*np.conj(1j*dV)); leading=.5*abs(dV)**2
 # generator vector magnitude is not itself a rigorous map validity estimate
 delta=np.stack([grad[:,2].real,grad[:,3].real,-grad[:,0].real,-grad[:,1].real],axis=1)
 out.append(dict(id=id,p=2,n=n,g=g,beta=abs(b/a),sigma=sigma,nu_min=min(abs(lam.imag)),nu_max=max(abs(lam.imag)),min_detuning=min(abs(den)),max_homological_residual=max(abs(res)),max_potential_expansion_error=max(abs(V-direct)),median_ratio_H2_to_residual_pseudopotential=np.median(H2/leading),p05_ratio=np.quantile(H2/leading,.05),p95_ratio=np.quantile(H2/leading,.95),max_first_generator_vector_norm=np.max(np.linalg.norm(delta,axis=1))))
 for i in range(len(X)):values.append(dict(id=id,start=i,H2=H2[i],residual_ponderomotive=leading[i],ratio=H2[i]/leading[i],homological_residual=abs(res[i])))
pd.DataFrame(out).to_csv(r/'resolvent_summary.csv',index=False);pd.DataFrame(values).to_csv(r/'resolvent_individual.csv',index=False);print(pd.DataFrame(out).to_string(index=False))
