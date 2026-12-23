"""Diagnostic ablation of V19 central estimates, never used as RF ground truth."""
from tables_v21 import save
from three_phase_trap.retention_v21 import *
from three_phase_trap import predict_v19 as v19
from scipy.optimize import brentq
from three_phase_trap.voltages import phase_voltages
from three_phase_trap.geometry import phase_for_electrode

def mechanism():
    rows=[]
    for name,l in LAM.items():
        for m in KEYS:
            p = v19.families(field(name,m))
            x,valid = v19.inverse(X[:P['n']],p)
            def geometry(r):
                return v19.protection(r,p)[0]-1
            def gradient(r):
                _,chi,d = v19.protection(r,p)
                return chi+.5*d-.27
            a = brentq(geometry,0,1)
            b = brentq(gradient,0,1) if gradient(1)>0 else 1.
            z,v = x[valid].T
            def twice_U(r):
                return sum(abs(y)**2 for y in v19.evaluate(r,p))
            def check(r):
                return (abs(z)<r)&(abs(v)**2+twice_U(z)<twice_U(r)+(np.imag(z.conj()*v)/r)**2)
            joint = check(min(a,b))
            np.testing.assert_array_equal(joint,v19.central(x[valid],p))
            arr = get('base',name,m,P['n'])[valid]
            kept = arr[:,0]<0
            rows.append([name,l,m,valid.sum(),a,b,min(a,b),twice_U(min(a,b))/twice_U(1),
                         twice_U(min(a,b))/twice_U(.5)*.5**6*(1+(l*BETA*.5**4)**2),
                         check(1).mean(),check(a).mean(),joint.mean(),kept.mean(),
                         sum(joint&~kept),sum(~joint&kept)])
    save('mechanism',rows,'name lambda M covered a_geo a_grad_capped a U_a_over_U_edge U2_a_over_g2 barrier_only with_aperture with_gradient RF_covered false_keep false_loss')

def hardware():
    rows=[]
    t = np.arange(128)/128
    v = phase_voltages(t,1.,1.)
    for label,abc in [('ABC',v),('reverse',dict(A=v['A'],B=v['C'],C=v['B'])),
                      ('standing',dict(A=v['A'],B=-v['A']/2,C=-v['A']/2)),
                      ('unbalanced',dict(A=v['A'],B=.7*v['B'],C=.4*v['C']))]:
        u = np.array([abc[phase_for_electrode(j)] for j in range(12)])
        modes = np.fft.fft(u,axis=0)/12
        np.testing.assert_allclose(modes[4],modes[8].conj(),atol=1e-14)
        for k,row in enumerate(modes):
            rows.append([label,k,np.sqrt(np.mean(abs(row)**2)),np.max(abs(row))])
    save('electrode_dft',rows,'drive k rms peak')

if __name__=='__main__':
    mechanism()
    hardware()
