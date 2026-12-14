"""Stage F: actual masks, fixed intensity and new-start identity."""
from pathlib import Path
import sys
import math
import numpy as np
import pytest
from scipy.stats import qmc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts/pra_counterrotating_multipoles'))
import ablation_replication_common as f
from ablation_statistics import paired_replicate,summarize


@pytest.mark.parametrize('scheme',['R','S'])
def test_actual_field_differences_are_exactly_n8(scheme):
    models={v:f.model(scheme,v)[0] for v in f.VARIANTS}
    for component in ('cosine','sine'):
        full=getattr(models['full'],component);no8=getattr(models['no8'],component)
        pure=getattr(models['n4'],component);two=getattr(models['n4n8'],component)
        assert np.array_equal(np.delete(full,8),np.delete(no8,8))
        assert np.array_equal(np.delete(two,8),np.delete(pure,8))
        assert no8[8]==pure[8]==0 and full[8]==two[8]
        assert np.count_nonzero(pure)<=1 and np.count_nonzero(two)<=2
    assert len({m.coupling for m in models.values()})==1


def test_leading_intensity_match_is_not_retuned_by_variant():
    for variant in f.VARIANTS:
        r,_,ur=f.model('R',variant);s,_,us=f.model('S',variant)
        assert np.all(s.cosine==0)
        assert np.array_equal(r.sine,s.sine)
        assert us/ur==pytest.approx(math.sqrt(2),rel=2e-15)
        ir=r.coupling**2*(abs(r.cosine[4])**2+abs(r.sine[4])**2)
        iss=s.coupling**2*abs(s.sine[4])**2
        assert ir==pytest.approx(iss,rel=1e-12)


def test_new_replicas_do_not_alias_historical_tail_ids():
    rows,archive=f.lab_starts()
    assert len(rows)==4096
    assert len({int(r['seed']) for r in rows})==16
    assert all(r['disposition']=='existing' for r in rows[:1024])
    assert all(r['disposition']=='frozen_new' for r in rows[1024:])
    # Same integer ID 1024, deliberately different scramble/actual state.
    state=np.array([float(rows[1024][k]) for k in ('x_R','y_R','vx_Romega','vy_Romega')])
    assert not np.array_equal(state,archive[1024])
    assert int(rows[1024]['seed'])==20261205
    points=qmc.Sobol(d=4,scramble=True,seed=20261205).random_base2(8)
    expected=.9375*np.sqrt(points[:,0])*np.column_stack((np.cos(2*np.pi*points[:,1]),np.sin(2*np.pi*points[:,1]))).T
    actual=np.array([[float(r['x_R']),float(r['y_R'])] for r in rows[1024:1280]])
    assert np.max(abs(actual-expected.T))<1e-15


def test_paired_scramble_CI_uses_four_replicates_not_1024_particles():
    reps=[]
    for gain in (0,1,2,3):
        baseline={i:'escaped' for i in range(256)}
        treatment={i:'retained' if i<gain else 'escaped' for i in baseline}
        reps.append(paired_replicate(treatment,baseline))
    result=summarize(reps)
    expected_mean=1.5*100/256
    expected_half=3.182446305284263*np.std([0,1,2,3],ddof=1)/2*100/256
    assert result['df']==3 and result['replicates']==4 and result['points']==1024
    assert result['delta_pp']==pytest.approx(expected_mean)
    assert result['CI95_low_pp']==pytest.approx(expected_mean-expected_half)
    assert result['CI95_high_pp']==pytest.approx(expected_mean+expected_half)


def test_unknowns_withhold_point_and_CI_and_keep_full_population_bounds():
    rec=paired_replicate({0:'numerical_error',1:'retained'},{0:'retained',1:'escaped'})
    assert rec['delta_pp'] is None and rec['delta_lower_pp']==0 and rec['delta_upper_pp']==50
    result=summarize([rec,rec])
    assert result['points']==4 and result['unresolved_pairs']==2
    assert result['delta_pp'] is None and result['CI95_low_pp'] is None
    assert result['delta_lower_pp']==0 and result['delta_upper_pp']==50


def test_paired_ID_mismatch_is_rejected():
    with pytest.raises(ValueError,match='ID populations'):
        paired_replicate({1:'retained'},{2:'retained'})
