import json, numpy as np, math
from build_polys import solve,bracket,conj
from pathlib import Path
D=Path(__file__).resolve().parents[1]/'data';rows=[]
for d in json.loads((D/'polynomial_audit.json').read_text()):
 n=d['n'];g=d['g'];b=complex(*d['b']);s=1+n/2;A=np.array([[0,.5,g,0],[-.5,0,0,g],[0,0,0,.5],[0,0,-.5,0]])
 C={(n-k,k,0,0):b/(2*n)*math.comb(n,k)*1j**k for k in range(n+1)};Q,res=solve(C,n,A,s);K=bracket(conj(C),Q,g)
 r=np.linspace(.1,1,100);theta=np.linspace(0,2*np.pi,100);X=np.stack([r*np.cos(theta),r*np.sin(theta),r*0,r*0],axis=1);pred=sum(c.real*np.prod(X**np.array(m),axis=1) for m,c in K.items());target=.5*abs(b)**2*r**(2*n-2);rows.append(dict(n=n,residual=res,max_abs=float(max(abs(pred-target))),max_rel=float(max(abs(pred-target)/target))))
(D/'weak_limit.json').write_text(json.dumps(rows,indent=2));print(rows)
