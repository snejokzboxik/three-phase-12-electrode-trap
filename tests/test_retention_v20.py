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


def test_prediction_and_launch():
    from three_phase_trap.predict_v19 import families,evaluate,field,inverse,protection
    for name in C['spectra']:
        mod=model(name,REF)
        p=families(mod)
        z=.61+.23j
        f,h,df,dh=field(z,p)
        np.testing.assert_allclose([f,h,df,dh],evaluate(z,p)+evaluate(z,p,1))
        t=.34
        a=-np.conj(f*np.exp(-1j*t)+h*np.exp(1j*t))
        np.testing.assert_allclose([a.real,a.imag],mod.acceleration([z.real,z.imag],t))
        v=.002+.001j
        x=np.array([[z+np.conj(f+h),v+np.conj((df+dh)*v+1j*(h-f))]])
        pair,valid=inverse(x,p)
        assert valid[0]
        A,B=np.conj(df)*h,np.conj(dh)*f
        np.testing.assert_allclose(pair[0],[z-(A+B)/4-2*np.conj(1j*(dh-df)*v),
            v+(A-B)/(2j)+2*np.conj((df+dh)*v)])
        assert protection(z,p)[2]>=0

def test_checkpoint(tmp_path):
    path=tmp_path/'check.npz'
    a=checkpoint(path,b'a',lambda: np.ones(2))
    np.testing.assert_array_equal(a,checkpoint(path,b'a',lambda: None))
    with np.testing.assert_raises(ValueError):
        checkpoint(path,b'b',lambda: None)
