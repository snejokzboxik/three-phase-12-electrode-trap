"""Archive checks and metadata for V21."""
from three_phase_trap.retention_v21 import *
import pandas as pd
import platform
import matplotlib,scipy,numba,llvmlite,shutil

def verify():
    assert verify_old()==(D/'V20_manifest.sha256').read_text().split()[0]
    for directory in ['raw','audit']:
        for f in (D/directory).glob('*.npz'):
            with np.load(f) as a:
                assert len(str(a['key']))==64 and np.isfinite(a['result']).all()
    s=pd.read_csv(D/'survival.csv')
    t=pd.read_csv(D/'trials.csv')
    assert not t.duplicated(['case','name','M','id']).any()
    assert len(t)==100864
    assert np.allclose(s['sum']/s.n,s.S)
    assert not s.duplicated(['case','name','M','T']).any()
    pair=s.pivot(index=['case','name','M'],columns='T',values='S')
    assert (pair[1000]>=pair[5000]).all()
    a=pd.read_csv(old.OUT/'survival.csv')
    b=s[(s['case']=='base')&s.name.isin(TRIO)]
    joined=b.merge(a[a['mode']=='A'],on=['M','name','T'])
    assert len(joined)==len(b) and (joined.S_x==joined.S_y).all()
    c=pd.read_csv(D/'convergence.csv')
    d=pd.read_csv(D/'disputed.csv')
    assert c.disagree.sum()==len(d)
    v=pd.read_csv(D/'independent.csv')
    assert len(d.merge(v,on=['case','name','M','id']))==len(d)
    for f in [CFG,old.CFG,old.FEM]:
        shutil.copyfile(f,D/f.name)
    metadata={'python':platform.python_version(),**{p.__name__:p.__version__ for p in
             [np,scipy,pd,numba,llvmlite,matplotlib]}}
    (D/'versions.json').write_text(json.dumps(metadata,indent=2))
    print('Verified',len(t),'launch records,',len(s),'summaries,',len(v),'audited trajectories.')

if __name__=='__main__':
    verify()
