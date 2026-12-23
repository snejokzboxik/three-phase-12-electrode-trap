from three_phase_trap.retention_v20 import *
from time import perf_counter
import sys

if __name__=='__main__':
    if sys.argv[1]=='pilot':
        for m in (50000,100000,200000):
            for n in C['pilot']:
                t=perf_counter()
                a=scan('R44',m,n)
                print(m,n,[survived(a,h).mean() for h in C['periods']],perf_counter()-t,flush=True)
            fine=scan('R44',m,n,steps=128)
            print('refined',survived(fine,5000).mean(),np.sum(survived(fine,5000)!=survived(a,5000)),flush=True)
    elif sys.argv[1]=='main':
        cfg=tomllib.loads((ROOT/'configs/production_v20.toml').read_text())['production']
        n=cfg['n']
        step=cfg['steps']
        def series(ms):
            for name in C['spectra']:
                for m in ms:
                    a=scan(name,m,n,steps=step)
                    print(name,m,survived(a,5000).mean(),flush=True)
        series(MASSES)
        s=[survived(scan('R44',m,n,steps=step),5000).mean() for m in MASSES]
        i=np.argmax(np.abs(np.diff(s)))
        zoom=np.geomspace(*MASSES[i:i+2],cfg['refine_intervals']+1).round(6)
        series(zoom[1:-1])
        scan('S44',REF,n,True,step)
        keys=np.unique(np.r_[zoom,50000,200000,25000,100000])
        (OUT/'grid.json').write_text(json.dumps(dict(zoom=zoom.tolist(),keys=keys.tolist())))
        for name in ('R4','R44'):
            for m in keys:
                scan(name,m,cfg['key_n'],steps=step)
                for h in (64,cfg['key_steps']):
                    scan(name,m,n,steps=h)
                scan(name,m,64,steps=step,repeat=True)
                print('checked',name,m,flush=True)
    else:
        raise ValueError(sys.argv)
