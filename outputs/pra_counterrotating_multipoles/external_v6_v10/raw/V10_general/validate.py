import json, numpy as np,pandas as pd
from pathlib import Path
P=Path(__file__).parent;cfg=json.loads((P/'protocol.json').read_text());rng=np.random.default_rng(12617);errs=[];mx=[];grad=[]
for j in range(50):
 r=cfg['rows'][int(rng.integers(len(cfg['rows'])))];z=rng.uniform(0,.98)*np.exp(2j*np.pi*rng.random());f=h=df=dh=0j
 for k,a,b,c,d in r['terms']:
  a=complex(a,b);b=complex(c,d);f+=a*z**(k-1);h+=b*z**(k-1);df+=(k-1)*a*z**(k-2);dh+=(k-1)*b*z**(k-2)
 t=np.arange(128)*2*np.pi/128;v=f*np.exp(-1j*t)+h*np.exp(1j*t);truth=abs(f)**2+abs(h)**2;errs.append(abs(np.mean(abs(v)**2)-truth)/max(truth,1e-30));
 t=(np.angle(f)-np.angle(h))/2;mx.append(abs(abs(f*np.exp(-1j*t)+h*np.exp(1j*t))-(abs(f)+abs(h))));t=(np.angle(df)-np.angle(dh))/2;grad.append(abs(abs(df*np.exp(-1j*t)+dh*np.exp(1j*t))-(abs(df)+abs(dh))))
# Pure rotating quadrupole: z=e^{it/2} w, w''+i w'-w/4=i g conj(w).
# Eigenmode evaluation of the constant 4x4 system. Sampled event, not continuous certificate.
a=np.loadtxt(P/'starts_holdout.txt');Z=a[:,0]+1j*a[:,1];U=a[:,2]+1j*a[:,3];out=[]
for id in [64,66]:
 r=cfg['rows'][id];g=r['g'];v=g*np.sqrt(r['eta'])*U;zl=Z-1j*g*np.conj(Z);vl=v-1j*g*np.conj(v)+g*np.conj(Z);vl=vl-1j*zl/2
 M=np.array([[0,0,1,0],[0,0,0,1],[.25,g,0,1],[g,.25,-1,0]])
 eig,Q=np.linalg.eig(M);coef=np.linalg.solve(Q,np.vstack([zl.real,zl.imag,vl.real,vl.imag]));peak=np.zeros(len(Z));
 for lo in range(0,128000+1,2048):
  t=np.arange(lo,min(lo+2048,128001))*2*np.pi/128;ex=np.exp(t[:,None]*eig[None,:]);x=(ex*Q[0,:])@coef;y=(ex*Q[1,:])@coef;peak=np.maximum(peak,np.max(x.real*x.real+y.real*y.real,axis=0))
 y=peak<1;yRF=pd.read_csv(P/f'holdout128/{id}.csv').status.to_numpy()==1
 out.append(dict(id=id,label=r['label'],g=g,exact_sampled_survivors=int(y.sum()),rf_survivors=int(yRF.sum()),fate_disagreements=int(np.sum(y!=yRF)),max_real_eigenvalue=float(max(abs(eig.real))),expected_frequency_error=float(max(abs(np.sort(abs(eig.imag))-np.sort([np.sqrt(.25+g)]*2+[np.sqrt(.25-g)]*2))))))
res={'cross_term_relative_max':max(errs),'micro_envelope_absolute_max':max(mx),'gradient_envelope_absolute_max':max(grad),'exact_rotating_quadrupole':out};(P/'unit_validation.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
