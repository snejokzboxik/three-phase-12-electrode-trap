import numpy as np
import pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def jobs(path):
    out=[]
    for line in Path(path).read_text().splitlines():
        x=list(map(float,line.split())); i,g,e,phase,n=x[:5]; arr=np.array(x[5:]).reshape(int(n),5); k=arr[:,0].astype(int)-1
        f=np.zeros(k.max()+1,complex); h=f.copy(); f[k]=arr[:,1]+1j*arr[:,2]; h[k]=arr[:,3]+1j*arr[:,4]; out.append((int(i),g,e,phase,f,h))
    return out

def poly(c,z,j=0): return np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(c,j))
def norm(c,r,j): return np.polynomial.polynomial.polyval(r,np.abs(np.polynomial.polynomial.polyder(c,j)))
def lower(c,r):
    a=np.abs(c)*r**np.arange(len(c)); return max(0.,2*a.max()-a.sum())
def constants(f,h,r,v):
    F=[norm(f,r,j) for j in range(3)]; H=[norm(h,r,j) for j in range(3)]; m0,m1,m2=np.array(F)+H
    if r+m0>=1 or m1>=1: return None
    u=.5*(lower(f,r)**2+lower(h,r)**2)
    ext=norm(f,r+m0,2)+norm(h,r+m0,2)
    c0=.5*(F[1]*H[0]+H[1]*F[0]); c1=.5*(F[2]*H[0]+2*F[1]*H[1]+H[2]*F[0])
    b=(m1*m0+.5*ext*m0*m0+2*m1*v+m2*v*v)/(1-m1)
    R=.5*ext*m0*m0+m2*v*v+m1*b
    P=c0+2*m1*v; Dz=c1+2*m2*v; Dv=2*m1
    rem=R+Dz*v+Dv*b
    C=v*rem+b*P
    L=m1*m1+m2*m0
    return dict(m0=m0,m1=m1,m2=m2,U=u,B=b,R=R,P=P,Dz=Dz,Dv=Dv,C=C,L=L,rem=rem)

def primitive(f,h,z,V,t):
    F=poly(f,z); H=poly(h,z); Fp=poly(f,z,1); Hp=poly(h,z,1); ep=np.exp(1j*t)
    return -(np.conj(Fp)*H*ep**2-np.conj(Hp)*F/ep**2)/(2j)-2*np.conj((Fp/ep+Hp*ep)*V)

def scan(j,starts):
    i,g,e,phase,f,h=j; z=starts[:,0]+1j*starts[:,1]; V=g*np.sqrt(e)*(starts[:,2]+1j*starts[:,3]); vv=np.abs(V); E=.5*(vv**2+abs(poly(f,z))**2+abs(poly(h,z))**2); p=primitive(f,h,z,V,phase); Etilde=E-np.real(np.conj(V)*p)
    best=np.zeros(len(z)); br=np.zeros(len(z)); bv=br.copy(); best_plain=br.copy()
    for r in np.linspace(.035,.995,100):
        u=.5*(lower(f,r)**2+lower(h,r)**2)
        if u<=0: continue
        for alpha in np.linspace(.35,1,14):
            v=alpha*np.sqrt(2*u); c=constants(f,h,r,v)
            if c is None or c['C']<=0: continue
            # Uncorrected instantaneous energy bound for comparison, E'=V·(Q+R).
            q=2*(.5*(norm(f,r,1)*norm(h,r,0)+norm(h,r,1)*norm(f,r,0)))+2*c['m1']*v
            threshold=min(u,v*v/2)
            valid=(abs(z)<r)&(vv<v)
            t=np.where(valid,np.maximum(0,(threshold-Etilde-v*c['P'])/c['C'])/(2*np.pi),0)
            # safety: equality is excluded; output supremum of sufficient horizon.
            plain=np.where(valid,np.maximum(0,(threshold-E)/(v*(q+c['R'])))/(2*np.pi),0)
            best_plain=np.maximum(best_plain,plain)
            improve=t>best; best=np.maximum(best,t); br[improve]=r; bv[improve]=v
    return pd.DataFrame(dict(field=i,start=np.arange(len(z)),cert_rf=best,plain_rf=best_plain,r=br,v=bv,E=E))

def main():
    js=jobs(ROOT/'data/jobs_v10.txt'); st=np.loadtxt(ROOT/'data/starts_v10.txt'); all_=[]
    for j in js:
        all_.append(scan(j,st))
    st2=np.loadtxt(ROOT/'data/starts_v10_mixed.txt');
    for j in jobs(ROOT/'data/jobs_v10_mixed.txt'): all_.append(scan(j,st2))
    df=pd.concat(all_,ignore_index=True); df.to_csv(ROOT/'data/cert_v10.csv',index=False)
    # Explicit amplitude scaling: preserve normalized law; independent common starting sample.
    st=np.loadtxt(ROOT/'data/starts_long.txt'); rows=[]
    for j in jobs(ROOT/'data/jobs_long.txt'):
        i,g,e,p,f,h=j
        for scale in [1,.5,.25,.125,.0625,.03125]:
            d=scan((i,g*scale,e,p,f*scale,h*scale),st); d['scale']=scale; rows.append(d)
    pd.concat(rows,ignore_index=True).to_csv(ROOT/'data/cert_scaled.csv',index=False)
if __name__=='__main__': main()
