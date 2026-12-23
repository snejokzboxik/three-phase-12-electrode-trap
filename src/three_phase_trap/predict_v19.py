"""V19 (14 Dec 2026, pp. 2-3), reconstructed for laboratory starts."""
from .retention_v20 import *
from scipy.optimize import brentq

def families(mod):
    c,s=quadratures(mod).T
    return np.column_stack(((c+1j*s)/2,(c-1j*s)/2))

def evaluate(z,p,order=0):
    result=[]
    for col in p.T:
        poly=np.zeros(4*len(p),complex)
        poly[3::4]=col
        result.append(np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(poly,order)))
    return result

def inverse(x,p):
    # Real-linear inverse of V + conj(D V) = W at phase zero.
    z,v=x.T
    Z=z.copy()
    valid=np.ones(len(z),bool)
    for _ in range(160):
        new=z-np.conj(sum(evaluate(Z,p)))
        valid &= abs(new)<1
        new=np.where(valid,new,0j)
        if np.max(abs(new-Z))<1e-14:
            Z=new
            break
        Z=new
    f,h=evaluate(Z,p)
    df,dh=evaluate(Z,p,1)
    d=df+dh
    w=v-np.conj(1j*(h-f))
    V=(w-np.conj(d*w))/(1-abs(d)**2)
    err=np.maximum(abs(Z+np.conj(f+h)-z),abs(V+np.conj(d*V)-w))
    valid &= (err<1e-11)&(abs(d)<1)
    A,B=np.conj(df)*h,np.conj(dh)*f
    P=-(A-B)/(2j)-2*np.conj(d*V)
    S=(A+B)/4+2*np.conj(1j*(dh-df)*V)
    return np.column_stack((Z-S,V-P)),valid

def protection(z,p):
    r=np.abs(z)
    mu=sum(map(np.abs,evaluate(z,p)))
    chi=sum(map(np.abs,evaluate(z,p,1)))
    D=mu*sum(map(np.abs,evaluate(z,p,2)))
    for i,row in enumerate(p):
        k=4*(i+1)
        D+=(k-1)*sum(abs(row))*((r+mu)**(k-2)-r**(k-2)-(k-2)*mu*r**(k-3))
    return r+mu,chi,D

def central(x,p):
    def bound(r):
        geo,chi,d=protection(r,p)
        return max(geo-1,chi+.5*d-.27)
    a=brentq(bound,0.,1.)
    z,v=x.T
    energy=abs(v)**2+sum(abs(y)**2 for y in evaluate(z,p))
    barrier=sum(abs(y)**2 for y in evaluate(a,p))+(np.imag(np.conj(z)*v)/a)**2
    return (abs(z)<a)&(energy<barrier)

@njit(inline='always')
def field(z,p):
    z2=z*z
    z4=z2*z2
    f=h=df=dh=0j
    for j in range(len(p)-1,-1,-1):
        f=f*z4+p[j,0]
        h=h*z4+p[j,1]
        df=df*z4+(4*j+3)*p[j,0]
        dh=dh*z4+(4*j+3)*p[j,1]
    return f*z2*z,h*z2*z,df*z2,dh*z2

@njit(parallel=True)
def slow(x,p,grid,periods):
    dt=2*np.pi/32
    out=np.full(len(x),-1.)
    for i in prange(len(x)):
        z,v=x[i,0],x[i,1]
        for j in range(32*periods+1):
            f,h,df,dh=field(z,p)
            if abs(z)+abs(f)+abs(h)>=1:
                out[i]=j/32
                break
            u,w=(z.real+1.01)*400/2.02,(z.imag+1.01)*400/2.02
            a,b=int(u),int(w)
            u,w=u-a,w-b
            D=(1-u)*((1-w)*grid[a,b]+w*grid[a,b+1])+u*((1-w)*grid[a+1,b]+w*grid[a+1,b+1])
            if abs(df)+abs(dh)+.5*D>.27:
                out[i]=j/32
                break
            acc=-df.conjugate()*f-dh.conjugate()*h
            v+=dt*acc*(.5 if j==0 else 1.)
            z+=dt*v
    return out

def predict(name,m,n,b=False):
    mod=model(name,m,b)
    p=families(mod)
    x,valid=inverse(starts(n),p)
    def resolved():
        if max(np.count_nonzero(p,axis=0))<=1:
            return np.where(central(x,p),-1.,0.)
        g=np.linspace(-1.01,1.01,401)
        grid=protection(g[:,None]+1j*g[None,:],p)[2]
        return slow(x,p,grid,max(C['periods']))
    def run():
        return np.where(valid,resolved(),-2.)
    path=OUT/'pred'/f'{name}_{m:.6f}_{b}_{n}.npz'
    return checkpoint(path,Path(__file__).read_bytes()+CFG.read_bytes()+p.tobytes()+x.tobytes(),run)

