"""Independent fixed-step DOP853 with SciPy tableau plus adaptive V12 events."""
from three_phase_trap.retention_v20 import *
from three_phase_trap.dimensionless_dynamics_v12 import integrate_segment
from scipy.integrate import DOP853
import pandas as pd

@njit
def dop(z,v,p,A,B,steps,periods):
    h=2*np.pi/steps
    K=np.empty((12,2),np.complex128)
    peak=abs(z)
    for i in range(steps*periods):
        for j in range(12):
            r=z
            u=v
            for l in range(j):
                r+=h*A[j,l]*K[l,0]
                u+=h*A[j,l]*K[l,1]
            K[j,0]=u
            K[j,1]=force(r,p[i%steps,j])
        for j in range(12):
            z+=h*B[j]*K[j,0]
            v+=h*B[j]*K[j,1]
        peak=max(peak,abs(z))
        if peak>=1:
            return (i+1)/steps,peak
    return -1.,peak

def check():
    grid=json.loads((OUT/'grid.json').read_text())
    rows=[]
    for m in [25000,50000,*grid['zoom'],200000]:
        name='R44'
        mod=model(name,m)
        a=scan(name,m,512,steps=128)
        b=scan(name,m,512,steps=256)
        keep=survived(a,5000)
        ids=[np.argmax(np.where(keep,a[:,1],-1)),np.argmax(a[:,0]),np.argmin(np.where(keep,np.inf,a[:,0]))]
        ids.extend(np.flatnonzero(keep!=survived(b,5000))[:4])
        for i in dict.fromkeys(ids):
            x=starts(512)[i]
            def run():
                res=[]
                for steps in (24,48):
                    t=(np.arange(steps)[:,None]+DOP853.C)*2*np.pi/steps
                    c,s=quadratures(mod).T
                    p=np.cos(t[:,:,None])*c+np.sin(t[:,:,None])*s
                    res.extend(dop(*x,np.ascontiguousarray(p),DOP853.A,DOP853.B,steps,5000))
                horizon=12
                sol=integrate_segment(mod,x.view(float),0,horizon,max_step_rf=1/32)
                if sol.status=='numerical_error':
                    raise ArithmeticError(sol.message)
                return np.array(res+[sol.escape_period if sol.escape_period is not None else -1])
            path=OUT/'independent'/f'{m}_{i}.npz'
            r=checkpoint(path,Path(__file__).read_bytes()+x.tobytes()+quadratures(mod).tobytes(),run)
            rows.append([m,i,*a[i,:2],b[i,0],*r])
    pd.DataFrame(rows,columns='M id t128 peak128 t256 dop24 peak24 dop48 peak48 scipy12'.split()).to_csv(OUT/'independent.csv',index=False)

if __name__=='__main__':
    check()
