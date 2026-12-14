import numpy as np, itertools, math,json
from scipy.sparse import coo_matrix,eye
from scipy.sparse.linalg import spsolve
from scipy.linalg import expm
from pathlib import Path
D=Path(__file__).resolve().parents[1]/'data'

def basis(n):return [(i,j,k,n-i-j-k) for i in range(n+1) for j in range(n-i+1) for k in range(n-i-j+1)]
def solve(P,n,A,sigma):
 B=basis(n); idx={m:i for i,m in enumerate(B)}; r=[];c=[];v=[]
 for l,m in enumerate(B):
  for i in range(4):
   if not m[i]:continue
   for j in range(4):
    if A[i,j]==0:continue
    z=list(m);z[i]-=1;z[j]+=1;r.append(idx[tuple(z)]);c.append(l);v.append(m[i]*A[i,j])
 M=coo_matrix((v,(r,c)),shape=(len(B),len(B))).tocsc()+1j*sigma*eye(len(B),format='csc')
 rhs=np.array([P.get(m,0j) for m in B]);q=spsolve(M,rhs);res=np.linalg.norm(M@q-rhs)/max(np.linalg.norm(rhs),1e-300)
 return dict(zip(B,q)),res

def conj(P):return {m:np.conj(c) for m,c in P.items()}
def deriv(P,i):return {tuple(m[j]-(i==j) for j in range(4)):c*m[i] for m,c in P.items() if m[i] and c!=0}
def bracket(P,Q,g):
 R={}
 for i,j,sgn in [(0,2,1),(1,3,1),(2,0,-1),(3,1,-1)]:
  for a,c in deriv(P,i).items():
   for b,d in deriv(Q,j).items():
    m=tuple(x+y for x,y in zip(a,b));R[m]=R.get(m,0j)+sgn*c*d/g
 return R

def write(P,name):
 # preserve all nonzero coefficients; remove floating noise only if exactly zero
 terms=[(m,c) for m,c in P.items() if c!=0];
 with (D/name).open('w') as f:
  f.write(str(len(terms))+'\n');
  for m,c in terms:f.write(' '.join(map(str,m))+f' {c.real:.17g} {c.imag:.17g}\n')
 return len(terms)

def main():
 out=[]
 for line in (D/'jobs_focus.txt').read_text().splitlines():
  v=line.split(); id=int(v[0]);
  if id not in [3,5,131]:continue
  g,eta,phase=map(float,v[1:4]);t=np.array(v[5:],float).reshape(-1,5);n=int(t[1,0]);a=complex(*t[0,1:3])*np.exp(-1j*phase);b=complex(*t[1,3:5])*np.exp(1j*phase);sigma=1+n/2
  # X=(x,y,Px/g,Py/g), Poisson tensor J/g for scaled variables
  A=np.array([[0,.5,g,0],[-.5,0,0,g],[-a.real/g,a.imag/g,0,.5],[a.imag/g,a.real/g,-.5,0]])
  C={(n-k,k,0,0):b/(2*n)*math.comb(n,k)*1j**k for k in range(n+1)}
  Q,r=solve(C,n,A,sigma);K=bracket(conj(C),Q,g);H2={m:complex(c.real) for m,c in K.items()}; B=bracket(C,Q,g);S2,r2=solve({m:c/2 for m,c in B.items()},2*n-2,A,2*sigma)
  counts=[write(P,f'{id}_{nm}.txt') for P,nm in [(Q,'Q'),(H2,'H2'),(S2,'S2')]]
  np.savetxt(D/f'{id}_A.txt',A);lam=np.linalg.eigvals(A);d1=min(abs(1j*sigma+np.array(basis(n))@lam));d2=min(abs(2j*sigma+np.array(basis(2*n-2))@lam));
  out.append(dict(id=id,n=n,g=g,eta=eta,phase=phase,a=[a.real,a.imag],b=[b.real,b.imag],sigma=sigma,res1=r,res2=r2,detuning1=d1,detuning2=d2,terms=counts))
 (D/'polynomial_audit.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__':main()
