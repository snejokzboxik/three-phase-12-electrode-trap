"""Targeted escalation after initial validation, kept separate from primary estimates."""
from check_v20 import *
from three_phase_trap.retention_v20 import *
from three_phase_trap.dimensionless_dynamics_v12 import integrate_segment

def audit():
    df=pd.read_csv(OUT/'independent.csv')
    trials=pd.read_csv(OUT/'trials.csv')
    cases=[('R44',r.M,r.id) for r in df.itertuples() if len({v<0 for v in (r.dop24,r.dop48,r.t128,r.t256)})>1]
    cases.extend((r.name,r.M,r.id) for r in trials.itertuples() if r.hidden)
    rows=[]
    for name,m,i in cases:
        x=starts(512)[i]
        mod=model(name,m)
        def run():
            y=[]
            for steps in (96,192):
                t=(np.arange(steps)[:,None]+DOP853.C)*2*np.pi/steps
                c,s=quadratures(mod).T
                p=np.cos(t[:,:,None])*c+np.sin(t[:,:,None])*s
                y.extend(dop(*x,np.ascontiguousarray(p),DOP853.A,DOP853.B,steps,5000))
            for h in (128,256,512):
                y.extend(rf(mod,x[None,:],h,5000)[0])
            if name=='R4':
                sol=integrate_segment(mod,x.view(float),0,50,rtol=1e-12,atol=1e-14,max_step_rf=1/128)
                if sol.status=='numerical_error':
                    raise ArithmeticError(sol.message)
                y.append(sol.escape_period if sol.escape_period is not None else -1)
            else:
                y.append(-2)
            return np.array(y)
        r=checkpoint(OUT/'audit'/f'{name}_{m}_{i}.npz',Path(__file__).read_bytes()+Path(__file__).with_name('check_v20.py').read_bytes()+x.tobytes()+quadratures(mod).tobytes(),run)
        rows.append([name,m,i,*r])
    pd.DataFrame(rows,columns='name M id dop96 peak96 dop192 peak192 t128 p128 hidden128 t256 p256 hidden256 t512 p512 hidden512 scipy50'.split()).to_csv(OUT/'fine.csv',index=False)
    rows=[]
    for name in ['R8','R16','S44']:
        for m in [25000,50000,200000]:
            a=scan(name,m,512,steps=128)
            b=scan(name,m,512,steps=256)
            for t in C['periods']:
                k,u=survived(a,t),survived(b,t)
                rows.append([name,m,t,k.mean(),u.mean(),sum(k!=u)])
    pd.DataFrame(rows,columns='name M T S128 S256 disagreements'.split()).to_csv(OUT/'extra_steps.csv',index=False)

if __name__=='__main__':
    audit()
