"""Audit disputed V21 launches and nearby retained controls with DOP853."""
from tables_v21 import save
from three_phase_trap.retention_v21 import *
from check_v20 import dop
from scipy.integrate import DOP853
from three_phase_trap.dimensionless_dynamics_v12 import integrate_segment
import pandas as pd

def audit():
    df = pd.read_csv(D/'disputed.csv')
    sel = {(r.case,r.name,r.M,r.id) for r in df.itertuples()}
    trials = pd.read_csv(D/'trials.csv')
    for r in trials.query('hidden==1').itertuples():
        if r.case=='base' and r.name in TRIO and r.id<512:
            continue
        sel.add((r.case,r.name,r.M,r.id))
    for case in ['base','energy','random']:
        for m in [50000,KEYS[2]]:
            for name in (['L50','R8'] if case=='base' else ['R8','R44']):
                a = get(case,name,m,P['fine_n'])
                sel.add((case,name,m,int(np.argmax(np.where(a[:,0]<0,a[:,1],-1)))))
    rows = []
    for case,name,m,i in sorted(sel):
        phi = phase_of(case,i)
        mod = field(name,m,case,phi)
        x = initial(case,m)[i]
        def run():
            vals = []
            for h in [128,256,512]:
                path = D/'raw'/f'{case}_{name}_{m:.6f}_{h}_{i//64*64}_64.npz'
                if h<=256 and (path.exists() or (case=='base' and name in TRIO and i<256)):
                    a = get(case,name,m,(i//64+1)*64,h)[i]
                else:
                    a = old.rf(mod,x[None,:],h,5000)[0]
                vals.extend(a)
            for steps in [48,96]:
                t = (np.arange(steps)[:,None]+DOP853.C)*2*np.pi/steps
                c,s = old.quadratures(mod).T
                p = np.cos(t[:,:,None])*c+np.sin(t[:,:,None])*s
                vals.extend(dop(*x,np.ascontiguousarray(p),DOP853.A,DOP853.B,steps,5000))
            independent = replace(field(name,m,case),phase_rad=phi)
            sol = integrate_segment(independent,x.view(float),0,10,max_step_rf=1/32)
            if sol.status=='numerical_error':
                raise ArithmeticError(sol.message)
            vals.append(sol.escape_period if sol.escape_period is not None else -1)
            return np.array(vals)
        path = D/'audit'/f'{case}_{name}_{m:.6f}_{i}.npz'
        sig = SIGN+Path(__file__).read_bytes()+Path(__file__).with_name('check_v20.py').read_bytes()
        result = old.checkpoint(path,sig+path.name.encode()+x.tobytes(),run)
        rows.append([case,name,m,i,*result])
    save('independent',rows,'case name M id v128 p128 hidden128 v256 p256 hidden256 v512 p512 hidden512 d48 peak48 d96 peak96 scipy10')

if __name__=='__main__':
    audit()
