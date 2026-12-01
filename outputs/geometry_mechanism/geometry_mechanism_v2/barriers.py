import numpy as np,pandas as pd,heapq,time
from numba import njit
from pathlib import Path
@njit(cache=True)
def flood(w,inside):
 n=len(w); d=np.full((n,n),np.inf); q=[(0.,0,0)]; q.pop()
 for i in range(1,n-1):
  for j in range(1,n-1):
   if inside[i,j] and (not inside[i-1,j] or not inside[i+1,j] or not inside[i,j-1] or not inside[i,j+1]):
    d[i,j]=w[i,j];heapq.heappush(q,(d[i,j],i,j))
 while len(q):
  v,i,j=heapq.heappop(q)
  if v>d[i,j]:continue
  for di,dj in ((-1,0),(1,0),(0,-1),(0,1)):
   ii=i+di;jj=j+dj
   if ii<0 or ii>=n or jj<0 or jj>=n or not inside[ii,jj]:continue
   z=max(v,w[ii,jj])
   if z<d[ii,jj]:d[ii,jj]=z;heapq.heappush(q,(z,ii,jj))
 return d

def psi(z,c):
 k=c[0];p=np.zeros(44,complex);q=p.copy();p[3::4]=4*np.arange(1,12)*c[1:12];q[3::4]=4j*np.arange(1,12)*c[12:23]
 return k*k/4*(abs(np.polynomial.polynomial.polyval(z,p))**2+abs(np.polynomial.polynomial.polyval(z,q))**2)
scale=100000*1.6605390666e-27*.008**2*(2*np.pi*1e5)**2/1.602176634e-19
if __name__=='__main__':
 cases=pd.read_csv('cases.csv');co=np.load('coeff.npy');a=pd.read_csv('avg_h0.25_28_35.csv'); rows=[]; preds=[]; ts=time.time()
 for i,c in enumerate(co):
  p,q=c[1:12],c[12:23];A=4*abs(p[0]);B=8*abs(p[1]);k=c[0];r=np.linspace(0,1,10001); val=psi(r*np.exp(1j*np.pi/4),c); rb=(3*A/(7*B))**.25 if B>0 else np.inf
  if cases.iloc[i].scheme=='S':
   rr=min(1,rb); two=k*k/4*(A*rr**3-B*rr**7)**2
  else:two=k*k/2*(A*A+B*B)
  result=[i,rb*8,two*scale]
  for n in [201,401]:
   # extend grid by one cell to have all disk-edge cells interior to rectangular array
   ax=np.linspace(-1.01,1.01,n);z=ax[:,None]+1j*ax[None,:];inside=abs(z)<=1;w=psi(z,c);d=flood(w,inside);result.append(d[n//2,n//2]*scale)
   if i in range(28,36):
    sub=a[a.case==i].copy();ix=np.clip(np.rint((sub.X+1.01)/(2.02)*(n-1)).astype(int),0,n-1);iy=np.clip(np.rint((sub.Y+1.01)/(2.02)*(n-1)).astype(int),0,n-1);bar=d[ix,iy];tmp=sub[['case','model','id','energy']].copy();tmp['grid']=n;tmp['barrier']=bar;tmp['margin_eV']=(tmp.energy-bar)*scale;preds.append(tmp)
  rows.append(result)
 print('seconds',time.time()-ts);pd.DataFrame(rows,columns=['case','two_mode_rb_mm','two_mode_barrier_eV','full_grid201_barrier_eV','full_grid401_barrier_eV']).to_csv('barriers.csv',index=False);pd.concat(preds).to_csv('energy_accessibility.csv',index=False)
