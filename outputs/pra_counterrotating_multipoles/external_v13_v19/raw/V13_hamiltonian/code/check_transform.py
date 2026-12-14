import numpy as np,json
from pathlib import Path
from generate import poly,diff
# generate.py currently builds headers on import; values are unchanged.
D=Path(__file__).resolve().parents[1]/'data'

def evalp(p,x):
 m=np.array(list(p));c=np.array(list(p.values()));return np.prod(x[:,None,:]**m[None,:,:],axis=2)@c

def grad(p,x):return np.stack([evalp(diff(p,j),x) for j in range(4)],1)

def check(d):
 i=d['id'];g=d['g'];n=d['n'];sigma=d['sigma'];b=complex(*d['b']);A=np.loadtxt(D/f'{i}_A.txt');Q=poly(D/f'{i}_Q.txt');S=poly(D/f'{i}_S2.txt');H=poly(D/f'{i}_H2.txt');J=np.block([[np.zeros((2,2)),np.eye(2)],[-np.eye(2),np.zeros((2,2))]])/g
 rng=np.random.default_rng(20261206+i); N=64;ang=rng.uniform(0,2*np.pi,N);r=rng.uniform(.25,.9,N);x=np.stack([r*np.cos(ang),r*np.sin(ang),rng.uniform(-1.5,1.5,N),rng.uniform(-1.5,1.5,N)],axis=1);t=rng.uniform(0,4*np.pi,N)
 def s1(x,t,e):return (2*e*np.real(grad(Q,x)*np.exp(1j*sigma*t[:,None])))@J.T
 def s2(x,t,e):return (2*e*e*np.real(grad(S,x)*np.exp(2j*sigma*t[:,None])))@J.T
 def mp(x,t,e,order):
  dx=s1(x,t,e)
  if order==1:return x+dx
  return x+s1(x+.5*dx,t,e)+s2(x,t,e)
 def full(y,t,e):
  w=y[:,0]+1j*y[:,1];f=e*b*w**(n-1)*np.exp(1j*sigma*t);u=np.zeros_like(y);u[:,2]=-f.real/g;u[:,3]=f.imag/g;return y@A.T+u
 rows=[]
 for order in [1,2]:
  for e in [1.,.5,.25,.125,.0625]:
   f=x@A.T+e*e*grad(H,x).real@J.T;h=2e-6
   push=(mp(x+h*f,t+h,e,order)-mp(x-h*f,t-h,e,order))/(2*h)
   res=np.linalg.norm(push-full(mp(x,t,e,order),t,e),axis=1)
   rows.append(dict(id=i,order=order,epsilon=e,rms=float(np.sqrt(np.mean(res**2))),max=float(max(res))))
 return rows
if __name__=='__main__':
 import pandas as pd
 rows=sum([check(d) for d in json.loads((D/'polynomial_audit.json').read_text())],[]);df=pd.DataFrame(rows);df.to_csv(D/'pushforward_residual.csv',index=False);print(df.to_string(index=False))
