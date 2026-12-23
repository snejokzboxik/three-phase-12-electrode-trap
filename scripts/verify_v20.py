"""Supplemental paired crossing uncertainty and peak field diagnostics."""
from tables_v20 import *
from scipy.constants import elementary_charge,atomic_mass

def extra():
    rows=[]
    for name in names:
        mod=model(name,REF)
        # Real 2x2 matrix of E cosine/sine. Max over phase = largest singular value.
        z=np.exp(2j*np.pi*np.arange(16384)/16384)
        c,s=quadratures(mod).T/mod.coupling
        mask=np.arange(4,len(mod.sine),4)
        dc,ds=(z[:,None]**(mask-1)@np.column_stack([c,s])).T
        peak=np.max((abs(dc+1j*ds)+abs(dc-1j*ds))/2)
        rows.append([name,peak*250/.008,peak*voltage(name,REF,True)/.008])
    save('edge_fields',rows,'name peak_A_V_m peak_B_reference_V_m')
    for t in ts:
        rng=np.random.default_rng(C['seed']+1)
        weights=rng.multinomial(N,np.full(N,1/N),size=1000).T/N
        draws=[]
        for name in ['R4','R44']:
            mat=np.stack([survived(scan(name,m,N,steps=128),t) for m in ms])
            draws.append(np.array([crossing(row,.5) for row in (mat@weights).T]))
        diff=draws[1]-draws[0]
        print(t,np.nanquantile(diff,[.025,.975]))
        save(f'bootstrap_{t}',np.column_stack([*draws,diff]),'R4 R44 shift')

def verify():
    for sub in ['raw','pred','independent','audit']:
        for f in (OUT/sub).glob('*.npz'):
            with np.load(f) as d:
                assert np.isfinite(d['result']).all() and len(str(d['key']))==64
    df=pd.read_csv(OUT/'survival.csv')
    assert len(df)==320 and not df.duplicated(['mode','name','M','T']).any()
    assert (df[df['mode']=='B'].groupby(['name','T']).S.nunique()==1).all()
    assert np.all(df.S==df.retained/df.N)
    assert np.all(df.S.to_numpy().reshape(-1,2)[:,0]>=df.S.to_numpy().reshape(-1,2)[:,1])
    assert len(pd.read_csv(OUT/'trials.csv'))==81*N
    print('Verified checkpoints and summary invariants')

if __name__=='__main__':
    extra()
    verify()

