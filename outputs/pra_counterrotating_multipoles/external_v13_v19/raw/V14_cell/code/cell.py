import numpy as np, pathlib, sys, time
from scipy.fft import fft,ifft,fftfreq
from scipy.ndimage import maximum_filter
from scipy.linalg import eigvals
D=pathlib.Path(__file__).resolve().parents[1]/'data'

def jobs():
 for l in (D/'jobs_focus.txt').read_text().splitlines():
  a=l.split(); id=int(a[0]); g,eta,phase=map(float,a[1:4]); terms=[]
  for i in range(int(a[4])):
   k,ar,ai,br,bi=map(float,a[5+i*5:10+i*5]);terms.append((int(k),complex(ar,ai),complex(br,bi)))
  yield id,g,eta,phase,terms

def calc(j,N=89,K=64):
 id,g,eta,phase,terms=j; axis=np.linspace(-1.1,1.1,N); dx=axis[1]-axis[0]; X,Y=np.meshgrid(axis,axis,indexing='ij'); R=X+1j*Y; rr=abs(R); ts=2*np.pi*np.arange(K)/K; E=np.exp(1j*ts); ks=fftfreq(K,1/K); den=np.zeros(K);den[1:]=-1/ks[1:]**2
 # solve frozen-centre periodic cell by fixed point, continuation from zero field
 z=R[...,None]+np.zeros((N,N,K),complex); valid=rr<=1.08; xi=z-R[...,None]; active=valid.copy(); err=np.zeros(R.shape)
 def eval(z):
  f=np.zeros_like(z);h=f.copy();v=f.copy(); df=f.copy();dh=f.copy()
  for k,a,b in terms:
   zp=z**(k-1); f+=a*zp;h+=b*zp;v+=(a*E.conj()+b*E)*zp*z/k;df+=(k-1)*a*z**(k-2);dh+=(k-1)*b*z**(k-2)
  return -np.conj(f*E.conj()+h*E),v.real,df*E.conj()+dh*E
 for scale in [.25,.5,.75,1.]:
  for it in range(150):
   z=R[...,None]+xi; z=np.where(active[...,None],z,0); A,_,_=eval(z); new=ifft(fft(scale*A,axis=-1)*den,axis=-1); err=np.max(abs(new-xi),axis=-1); active&=np.isfinite(err)&(np.max(abs(new),axis=-1)<.7); xi=np.where(active[...,None],.65*new+.35*xi,0)
   if np.max(np.where(active,err,0))<1e-11:break
  active &= err<1e-8
 z=R[...,None]+xi; z=np.where(active[...,None],z,0); A,V,Df=eval(z); xit=ifft(fft(xi,axis=-1)*(1j*ks),axis=-1); env=np.max(abs(z),axis=-1); env[~active]=np.nan
 # one-period linearization about constrained periodic cell; frozen compensating force is constant.
 M=np.broadcast_to(np.eye(4),(N,N,4,4)).copy(); dt=2*np.pi/(K*4); dfh=fft(Df,axis=-1)/K
 for i in range(K*4):
  a=2*np.pi*i/(K*4); b=a+dt; h0=np.sum(dfh*np.exp(1j*ks*a),axis=-1);h1=np.sum(dfh*np.exp(1j*ks*b),axis=-1)
  # kick drift kick, Hessian of Re analytic function
  M[...,2,:]+=dt/2*(-h0.real[...,None]*M[...,0,:]+h0.imag[...,None]*M[...,1,:]);M[...,3,:]+=dt/2*(h0.imag[...,None]*M[...,0,:]+h0.real[...,None]*M[...,1,:]);M[...,:2,:]+=dt*M[...,2:,:];M[...,2,:]+=dt/2*(-h1.real[...,None]*M[...,0,:]+h1.imag[...,None]*M[...,1,:]);M[...,3,:]+=dt/2*(h1.imag[...,None]*M[...,0,:]+h1.real[...,None]*M[...,1,:])
 rho=np.max(abs(np.linalg.eigvals(M)),axis=-1)
 # Average action on the constrained periodic cell. Derivatives evaluated with centered grid differences.
 zx,zy=np.gradient(xi,dx,dx,axis=(0,1),edge_order=2); Bx=1+zx;By=1j+zy
 Mxx=np.mean(abs(Bx)**2,axis=-1);Myy=np.mean(abs(By)**2,axis=-1);Mxy=np.mean((Bx.conj()*By).real,axis=-1)
 ax=np.mean((Bx.conj()*xit).real,axis=-1);ay=np.mean((By.conj()*xit).real,axis=-1)
 U=np.mean(V-.5*abs(xit)**2,axis=-1)
 ux,uy=np.gradient(U,dx,dx,edge_order=2); fx,fy=A.mean(axis=-1).real,A.mean(axis=-1).imag
 curl=np.gradient(ay,dx,axis=0)-np.gradient(ax,dx,axis=1)
 mxx_x,mxx_y=np.gradient(Mxx,dx,dx);myy_x,myy_y=np.gradient(Myy,dx,dx);mxy_x,mxy_y=np.gradient(Mxy,dx,dx)
 interior=active & ~maximum_filter(~active,size=3)
 # phase-specific coordinate map at injection
 ep=np.exp(1j*ks*phase); xi0=np.sum(fft(xi,axis=-1)/K*ep,axis=-1);dt0=np.sum(fft(xit,axis=-1)/K*ep,axis=-1); bx0=np.sum(fft(Bx,axis=-1)/K*ep,axis=-1);by0=np.sum(fft(By,axis=-1)/K*ep,axis=-1)
 grid=np.stack([fx,fy,env,rho,Mxx,Mxy,Myy,curl,mxx_x,mxx_y,mxy_x,mxy_y,myy_x,myy_y,xi0.real,xi0.imag,dt0.real,dt0.imag,bx0.real,bx0.imag,by0.real,by0.imag,interior.astype(float)],axis=-1)
 np.savez_compressed(D/f'cell_{id}_{N}_{K}.npz',axis=axis,grid=grid)
 ok=interior&(rr<1)&(env<1); print(id,N,K,'valid r<1',np.mean(active[rr<1]),'stable fraction in safe',np.mean(rho[ok]<1.001),'force check',np.max(abs((ux+fx+1j*(uy+fy))[ok])) if ok.any() else -1,flush=True)
if __name__=='__main__':
 ids=list(map(int,sys.argv[1].split(','))) if len(sys.argv)>1 else [3,5,131,78];N=int(sys.argv[2]) if len(sys.argv)>2 else 89;K=int(sys.argv[3]) if len(sys.argv)>3 else 64
 for j in jobs():
  if j[0] in ids:calc(j,N,K)
