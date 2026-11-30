import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from analyze_article_control_stage6 import paired,summarize

def rows(bits):
    return [dict(sample_id=f'r{rep:02d}_{i:06d}',status='retained' if bit else 'escaped',complete=True)
            for rep,values in enumerate(bits) for i,bit in enumerate(values)]

def test_pairing_uses_replica_means_and_preserves_covariance():
    a=rows([[1,0],[1,1],[0,1],[1,0]])
    b=rows([[0,0],[1,0],[0,0],[1,0]])
    result=paired(a,b)
    assert result['n_pairs']==8 and result['discordant']==3
    assert result['replicate_means']==[.5,.5,.5,0]
    assert result['mean']==.375
    assert result['se']==pytest.approx(.125)
    assert paired(a,a)['half_width']==0
    assert summarize(a)['mean']==.625

def test_unresolved_duplicate_and_missing_partner_block_estimates():
    a=rows([[1,0],[0,1]])
    with pytest.raises(ValueError):paired(a,a[:-1])
    with pytest.raises(ValueError):summarize(a+[a[0]])
    a[0]['complete']=False
    with pytest.raises(ValueError):summarize(a)
