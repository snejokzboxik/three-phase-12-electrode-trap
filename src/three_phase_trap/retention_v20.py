"""Paired first exits for the V12 two-quadrature polynomial, phase zero."""
import hashlib, json, os, tomllib
from pathlib import Path
import numpy as np
from scipy.constants import atomic_mass, elementary_charge
from numba import njit, prange
from .dimensionless_dynamics_v12 import DimensionlessRFModel

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/mass_dependent_retention_v20'
CFG=ROOT/'configs/retention_v20.toml'
FEM=ROOT/'configs/h50_v20.json'
C=tomllib.loads(CFG.read_text())['study']
H=json.loads(FEM.read_text())
REF=C['reference_u_e']
MASSES=np.geomspace(C['min_mass'],C['max_mass'],C['points']).round(6)
assert C['phase']==0

def voltage(name,m,b=False):
    return C['peak_V']*(m/REF*(2**.5 if name.startswith('S') else 1) if b else 1)

def model(name,m,b=False):
    n=int(name[1:])
    s=np.zeros(n+1,complex)
    c=s.copy()
    for k in range(4,n+1,4):
        if k%12:
            sign=1 if k%12==4 else -1
            s[k]=H['sine'][k][0]
            if name.startswith('R'):
                c[k]=1j*sign*s[k]
    r=C['radius_m']
    return DimensionlessRFModel.from_physical(c,s,charge_c=elementary_charge,
        mass_kg=m*atomic_mass, voltage_v=voltage(name,m,b),
        omega_rad_s=2*np.pi*C['frequency_Hz'],length_m=r,reference_radius_m=r,
        aperture_m=r,name=name)

def starts(n):
    u=np.random.default_rng(C['seed']).random((n,4))
    g=4*H['sine'][4][0]*model('R4',REF).coupling
    return (np.sqrt(u[:,::2])*np.exp(2j*np.pi*u[:,1::2])*
            [C['rmax'],g*np.sqrt(C['eta_reference'])])

def quadratures(mod):
    k=np.arange(4,len(mod.sine),4)
    return mod.coupling*k[:,None]*np.column_stack((mod.cosine[k],mod.sine[k]))

@njit(cache=False,inline='always')
def norm(z):
    return z.real*z.real+z.imag*z.imag

@njit(cache=False,inline='always')
def force(z,p):
    z3=z*z*z
    z4=z3*z
    d=p[-1]
    for i in range(len(p)-2,-1,-1):
        d=d*z4+p[i]
    return -(d*z3).conjugate()

@njit(cache=False)
def touches(a,b,c,d,depth):
    # Cubic Hermite in Bezier form. Convex hull inside disk certifies no hit.
    if norm(a)>=1 or norm(d)>=1:
        return True
    if max(norm(b),norm(c))<1:
        return False
    if depth==0:
        return True
    e,f,g=(a+b)/2,(b+c)/2,(c+d)/2
    j,k=(e+f)/2,(f+g)/2
    mid=(j+k)/2
    return touches(a,e,j,mid,depth-1) or touches(mid,k,g,d,depth-1)

@njit(cache=False,parallel=True)
def batch(x,p,periods):
    # Velocity Verlet, synchronized velocities. Exit time is upper step endpoint.
    n=len(p)-1
    h=2*np.pi/n
    out=np.zeros((len(x),3))
    for i in prange(len(x)):
        z,v=x[i,0],x[i,1]
        peak=norm(z)
        hit=-1.
        if peak>=1:
            hit=0.
        else:
            a=force(z,p[0])
            for t in range(periods):
                for j in range(n):
                    w=v+0.5*h*a
                    y=z+h*w
                    r=norm(y)
                    peak=max(peak,r)
                    if r>=1:
                        hit=t+(j+1)/n
                        break
                    a=force(y,p[j+1])
                    u=w+0.5*h*a
                    if max(norm(z+v*(h/3)),norm(y-u*(h/3)))>=1 and touches(z,z+v*(h/3),y-u*(h/3),y,24):
                        hit=t+(j+1)/n
                        out[i,2]=1
                        break
                    z,v=y,u
                if hit>=0:
                    break
        out[i,0]=hit
        out[i,1]=np.sqrt(peak)
    return out

def rf(mod,x,steps,periods):
    angles=np.arange(steps+1)*2*np.pi/steps
    p=np.column_stack((np.cos(angles),np.sin(angles)))@quadratures(mod).T
    p[-1]=p[0]
    return batch(np.ascontiguousarray(x),np.ascontiguousarray(p),periods)

def checkpoint(path,signature,make):
    path.parent.mkdir(exist_ok=True,parents=True)
    key=hashlib.sha256(signature).hexdigest()
    if path.exists():
        with np.load(path) as data:
            if str(data['key'])!=key:
                raise ValueError(f'Incompatible checkpoint {path}')
            return data['result']
    arr=make()
    if not np.isfinite(arr).all():
        raise ArithmeticError(path)
    temp=path.with_suffix(f'.{os.getpid()}.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f,result=arr,key=key)
    temp.replace(path)
    return arr

def scan(name,m,n,b=False,steps=C['steps'],repeat=False):
    mod=model(name,m,b)
    x=starts(n)
    base=f"{'B' if b else 'A'}_{name}_{m:.6f}_{steps}"
    sig=Path(__file__).read_bytes()+CFG.read_bytes()+FEM.read_bytes()+quadratures(mod).tobytes()
    rows=[]
    for i in range(0,n,64):
        xi=x[i:i+64]
        path=OUT/'raw'/f'{base}_{i}_{len(xi)}.npz'
        def run():
            return rf(mod,xi,steps,max(C['periods']))
        arr=checkpoint(path,sig+xi.tobytes()+base.encode(),run)
        if repeat:
            np.testing.assert_array_equal(arr,run())
        rows.append(arr)
    return np.vstack(rows)

def survived(arr,t):
    return (arr[:,0]<0)|(arr[:,0]>t)


