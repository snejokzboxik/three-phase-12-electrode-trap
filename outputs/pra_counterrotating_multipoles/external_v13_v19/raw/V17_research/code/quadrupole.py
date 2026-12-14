import numpy as np,pandas as pd
from certificate import ROOT,jobs,poly,norm

def solve(j,st):
    i,g,e,t,f,h=j; a=f[1]
    if not (0<abs(a)<.25): return None
    # exact rotating frame z=exp(it/2)w
    M=np.array([[0,0,1,0],[0,0,0,1],[.25-a.real,a.imag,0,1],[a.imag,.25+a.real,-1,0]])
    P=np.eye(4)[:2]; B=np.eye(4)[:,2:]; nu=np.sqrt([.25+abs(a),.25-abs(a)])
    projs=[(M@M+nu[1-k]**2*np.eye(4))/(nu[1-k]**2-nu[k]**2) for k in range(2)]
    z=st[:,0]+1j*st[:,1]; v=g*np.sqrt(e)*(st[:,2]+1j*st[:,3]); ep=np.exp(1j*t); d=poly(f,z)/ep+poly(h,z)*ep; dd=poly(f,z,1)/ep+poly(h,z,1)*ep; dt=1j*(-poly(f,z)/ep+poly(h,z)*ep)
    lab=z+np.conj(d); vel=v+np.conj(dd*v+dt); w=lab*np.exp(-.5j*t); wp=(vel-.5j*lab)*np.exp(-.5j*t); Y=np.array([w.real,w.imag,wp.real,wp.imag]); env=np.zeros(len(z)); G=0.
    for k,E in enumerate(projs):
        A=P@E; C=P@M@E/nu[k]; U=np.stack([(A@Y).T,(C@Y).T],axis=-1); env+=np.linalg.svd(U,compute_uv=False)[:,0]
        G+=np.linalg.norm(A@B,2)+np.linalg.norm(C@B,2)
    ff=f.copy();ff[1]=0; best=np.zeros(len(z)); pure=not np.any(ff) and not np.any(h)
    if pure: best=np.where(env<1,np.inf,0.)
    else:
        for r in np.linspace(.035,.999,200):
            c=norm(ff,r,0)+norm(h,r,0)
            if c>0: best=np.maximum(best,np.maximum(0,(r-env)/(2*np.pi*G*c)))
    return pd.DataFrame(dict(field=i,start=np.arange(len(z)),pure=pure,mode_envelope=env,green_bound=G,cert_rf=best,projector_defect=max(np.linalg.norm(projs[0]+projs[1]-np.eye(4)),max(np.linalg.norm(M@M@E+nu[k]**2*E) for k,E in enumerate(projs)))))

def main():
    out=[]
    for name in ['v10','v10_mixed']:
        st=np.loadtxt(ROOT/f'data/starts_{name}.txt')
        for j in jobs(ROOT/f'data/jobs_{name}.txt'):
            if len(j[4])<2:continue
            x=solve(j,st)
            if x is not None:out.append(x)
    pd.concat(out,ignore_index=True).to_csv(ROOT/'data/quad_certificate.csv',index=False)
if __name__=='__main__':main()
