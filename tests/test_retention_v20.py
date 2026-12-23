from three_phase_trap.retention_v20 import *
from three_phase_trap.dimensionless_dynamics_v12 import integrate_segment

def test_normalization_and_gradient():
    for name in C['spectra']:
        mod=model(name,REF)
        np.testing.assert_allclose(mod.coupling,.00954688,rtol=1e-6)
        for t in (0.,.4,2.9):
            z=.46-.73j
            a=force(z,quadratures(mod)@np.array([np.cos(t),np.sin(t)],complex))
            np.testing.assert_allclose([a.real,a.imag],mod.acceleration([z.real,z.imag],t),atol=1e-15)
        for m in MASSES:
            np.testing.assert_allclose(model(name,m,True).coupling,model(name,REF,True).coupling,rtol=1e-14)

def test_crossing():
    assert touches(.99,1.02,1.02,.99,24)
    assert not touches(.9,1.001,.9,.9,24)
    assert touches(.9,.91,.95,1.,24)
    mod=model('R44',REF)
    x=np.array([[1,0],[.98,.1],[0,0],[.3,.001]],complex)
    a=rf(mod,x,64,4)
    assert a[0,0]==0 and np.all(a[2:,0]==-1)
    assert 0<a[1,0]<.1
    assert np.all(a[:,2]==0)
    for i in (1,3):
        sol=integrate_segment(mod,x[i].view(float),0,4)
        assert (sol.escape_period is None)==(a[i,0]<0)

