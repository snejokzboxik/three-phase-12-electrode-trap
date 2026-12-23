from three_phase_trap.retention_v21 import *

def test_v21_rotation():
    for name in TRIO:
        for phi in [0,.38,3.7]:
            for t in [0,.2,2.7]:
                z = [.51,-.69]
                a = field(name,50000,'random',phi).acceleration(z,t)
                np.testing.assert_allclose(a,old.model(name,50000).acceleration(z,t+phi),atol=1e-15)

def test_v21_controls():
    for name,l in LAM.items():
        mod = field(name,50000)
        q = old.quadratures(mod)
        np.testing.assert_allclose(abs(q[0,0]),abs(old.quadratures(old.model('R4',50000))[0,0]))
        if l:
            np.testing.assert_allclose(abs(q[1,0]/q[0,0]),BETA*l)
        np.testing.assert_allclose(scale(name,'peak')*sum(abs(q[:,0])),abs(q[0,0]))
        np.testing.assert_allclose(scale(name,'rms')*np.linalg.norm(q[:,0]),abs(q[0,0]))
    for m in KEYS:
        np.testing.assert_allclose(abs(initial('energy',m)[:,1])**2*m,abs(X[:,1])**2*100000)
