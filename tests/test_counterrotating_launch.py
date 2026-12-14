"""Independent force, derivative and micromotion tests for the V5 launch adapter."""
import math
import numpy as np
import pytest
from three_phase_trap.counterrotating import (ideal_model,field_derivatives,micromotion,
    centre_to_lab,lab_to_centre,polar_reference_acceleration,global_map_deformation_bound)
from three_phase_trap.compiled_acceptance import compiled_rhs

PAIRS=((2,3),(2,4),(3,6),(4,8),(4,12),(6,12))


@pytest.mark.parametrize("p,n",PAIRS)
def test_force_against_polar_formula_finite_differences_and_compiled_backend(p,n):
    rng=np.random.default_rng(20261205+p+n)
    for beta in (0.,.25,.65892,1.):
        model=ideal_model(p,n,beta,.020672421867225108,phase_rad=.31)
        for tau in (0.,math.pi/2,231.45):
            xy=rng.normal(size=2)
            xy*=.91/np.linalg.norm(xy)
            expected=polar_reference_acceleration(p,n,beta,model.coupling,xy,tau,.31)
            np.testing.assert_allclose(model.acceleration(xy,tau),expected,rtol=2e-12,atol=2e-15)
            np.testing.assert_allclose(compiled_rhs(model,np.r_[xy,[.01,-.02]],tau)[2:],expected,rtol=2e-12,atol=2e-15)
            grad=field_derivatives(model,xy,tau)[0]
            delta=1e-6
            numeric=np.array([(model.potential_and_gradient(xy+delta*np.eye(2)[j],tau)[0]-
                               model.potential_and_gradient(xy-delta*np.eye(2)[j],tau)[0])/(2*delta) for j in range(2)])
            np.testing.assert_allclose(grad,numeric,rtol=2e-8,atol=2e-10)


@pytest.mark.parametrize("p,n",PAIRS)
def test_map_derivatives_and_full_velocity_chain_rule(p,n):
    model=ideal_model(p,n,.65892,.04,phase_rad=.37)
    centre=np.array([.65,-.3,.019,-.027])
    tau=.57
    lab,_=centre_to_lab(model,centre,tau)
    xi,jac,xi_t=micromotion(model,centre[:2],tau)
    h=1e-6
    numeric=np.column_stack([(micromotion(model,centre[:2]+h*np.eye(2)[j],tau)[0]-
                             micromotion(model,centre[:2]-h*np.eye(2)[j],tau)[0])/(2*h) for j in range(2)])
    np.testing.assert_allclose(jac,numeric,rtol=2e-8,atol=2e-11)
    plus=centre.copy();minus=centre.copy()
    plus[:2]+=h*centre[2:];minus[:2]-=h*centre[2:]
    derivative=(centre_to_lab(model,plus,tau+h)[0][:2]-centre_to_lab(model,minus,tau-h)[0][:2])/(2*h)
    np.testing.assert_allclose(lab[2:],derivative,rtol=2e-8,atol=1e-10)
    np.testing.assert_allclose(lab[2:],centre[2:]+jac@centre[2:]+xi_t,atol=1e-15)
    inverse=lab_to_centre(model,lab,tau)
    assert inverse.status=="converged"
    np.testing.assert_allclose(inverse.centre_state,centre,rtol=0,atol=5e-13)


def test_zero_field_origin_pure_alias_and_initial_outside_status():
    no_rf=ideal_model(2,None,0.,0.)
    state=np.array([.2,.3,.04,-.05])
    np.testing.assert_array_equal(centre_to_lab(no_rf,state,2.1)[0],state)
    np.testing.assert_array_equal(lab_to_centre(no_rf,state,2.1).centre_state,state)
    a,b=ideal_model(4,8,0.,.02),ideal_model(4,12,0.,.02)
    np.testing.assert_array_equal(a.cosine,b.cosine)
    np.testing.assert_array_equal(a.sine,b.sine)
    np.testing.assert_array_equal(centre_to_lab(a,[0.,0.,0.,0.],0.)[0],np.zeros(4))
    outside,info=centre_to_lab(ideal_model(2,None,0.,.08),[.7,-.7,0.,0.],0.)
    assert info["initial_outside_aperture"] and np.linalg.norm(outside[:2])>1


def test_nonregular_inverse_is_explicitly_unresolved_without_fallback():
    model=ideal_model(2,None,0.,1.)
    result=lab_to_centre(model,[.1,0.,0.,0.],0.)
    assert result.status=="unresolved" and result.centre_state is None
    with pytest.raises(ValueError,match="Jacobian"):
        centre_to_lab(model,[.1,0.,0.,0.],0.)


def test_disk_wide_near_identity_bound_for_all_frozen_pilot_modes():
    bounds=[global_map_deformation_bound(p,n,beta,.020672421867225108)
            for p,n in PAIRS for beta in (0.,.25,.65892,1.)]
    assert max(bounds)<1
    assert max(bounds)==pytest.approx(.020672421867225108*16)
