"""No new RF scans. Verify original model labels, transfer and bounded timing controls."""
from pathlib import Path
import hashlib,json,importlib.util,time
import numpy as np
import pandas as pd
from three_phase_trap import retention_v21 as v, predict_v19 as m
from theory_sources import cache,base
D=base/'outputs/unified_retention_theory_audit'
U=cache/'outputs/pra_counterrotating_multipoles'
Q=U/'external_v6_v10/raw/V10_general'
B=U/'external_v13_v19/raw'
V=B/'V19_research'
Z=cache/'output/retention_v19_ru'
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def audit():
    v.verify_old()
    for f,h in json.loads((v.D/'SHA256.json').read_text()).items():
        assert sha(base/f)==h
    manifest={p:h for h,p in (s.split(maxsplit=1) for s in (V/'SHA256SUMS.txt').read_text().splitlines())}
    sources={'./code/radial.py':B/'V18_research/code/model.py','./code/rf_scan.cpp':Q/'scan.cpp',
             './data/slow/v10_holdout/starts.txt':Q/'starts_holdout.txt','./code/slow.cpp':V/'code/slow.cpp',
             './data/dynamic_individual.csv':V/'data/dynamic_individual.csv'}
    for k,f in sources.items():
        assert sha(f)==manifest[k],k
    pd.DataFrame([(k,str(f.relative_to(cache)),sha(f)) for k,f in sources.items()],
                 columns=['original','equivalent','sha256']).to_csv(D/'source_identity.csv',index=False)
    spec=importlib.util.spec_from_file_location('original_radial',sources['./code/radial.py'])
    orig=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orig)
    starts=np.loadtxt(Q/'starts_holdout.txt')
    fields=json.loads((Q/'protocol.json').read_text())['rows']
    df=pd.read_csv(V/'data/dynamic_individual.csv')
    main=df[df.dataset.isin(['v10_holdout','mixed_external'])]
    out=main.groupby(['dataset','field'])[['RF','V10','V19']].mean()*100
    out.to_csv(D/'historical.csv')
    print(out.shape,out.sub(out.RF,axis=0).abs().mean())
    checks=[]
    for row in fields:
        i=row['id']
        p=np.zeros((max(t[0] for t in row['terms'])//4,2),complex)
        radial=all(sum(abs(complex(t[j],t[j+1]))>1e-14 for t in row['terms'])<=1 for j in (1,3))
        if not radial and i not in [102,103]:
            continue
        truth=main[(main.dataset=='v10_holdout')&(main.field==i)].sort_values('start').V19.to_numpy()
        r=orig.radial_features(row,starts,True)
        if radial:
            pred=orig.prediction(r,'muinc',.27,.5)
            # Independent threshold radius form for arbitrary orders, using original corrected H,L and radius.
            terms=np.array([[k,abs(complex(a,b)),abs(complex(c,d))] for k,a,b,c,d in row['terms']])
            k=terms[:,0]
            w=terms[:,1:].sum(1)
            def bound(x):
                mu=sum(w*x**(k-1))
                def chi(y): return sum(w*(k-1)*y**(k-2))
                return max(x+mu-1,(chi(x)+chi(x+mu))/2-.27)
            a=m.brentq(bound,0,1)
            alt=(r['rt']<a)&r['geo']
        else:
            for k,a,b,c,d in row['terms']:
                assert k%4==0
                p[k//4-1]=[complex(a,b),complex(c,d)]
            z=starts[:,0]+1j*starts[:,1]
            vel=row['g']*np.sqrt(row['eta'])*(starts[:,2]+1j*starts[:,3])
            f,h=m.evaluate(z,p)
            df1,dh=m.evaluate(z,p,1)
            A,B1=df1.conj()*h,dh.conj()*f
            x=np.column_stack((z-(A+B1)/4-2*np.conj(1j*(dh-df1)*vel),vel+(A-B1)/(2j)+2*np.conj((df1+dh)*vel)))
            grid=np.linspace(-1.01,1.01,401)
            delta=m.protection(grid[:,None]+1j*grid[None,:],p)[2]
            pred=m.slow(x,p,delta,1000)<0
            alt=pred
        checks.append([i,'central' if radial else 'slow',len(pred),sum(pred!=truth),sum(alt!=truth)])
    q=pd.DataFrame(checks,columns=['field','branch','n','different','alternative_diff'])
    print(q.groupby('branch').sum())
    q.to_csv(D/'replay.csv',index=False)
    transfer()
    timing()

def transfer():
    rows=[]
    t=pd.read_csv(v.D/'trials.csv')
    for case,name,mass,n in v.jobs():
        if name=='R44' or case=='random':
            continue
        key=v.alias(case,name,mass)
        a=t[(t['case']==key)&(t.name==name)&(t.M==mass)].sort_values('id')
        n=min(512,n)
        ref=a.exit_rf.to_numpy()[:n]<0
        p=m.families(v.field(name,mass,case,v.phase_of(case,0)))
        x,ok=m.inverse(v.initial(case,mass)[:n],p)
        pred=m.central(x[ok],p)
        y=ref[ok]
        rows.append([case,name,mass,n,len(y),y.mean(),pred.mean(),100*(pred.mean()-y.mean()),sum(pred&~y),sum(~pred&y)])
    a=pd.DataFrame(rows,columns='case name M n valid RF pred bias_pp FP FN'.split())
    a.to_csv(D/'transfer.csv',index=False)
    print(a.assign(mae=a.bias_pp.abs()).groupby('case').agg({'mae':'mean','FP':'sum','FN':'sum','valid':'sum','n':'sum'}))

def timing():
    # Recheck timing and labels, one small paired control, exclude compilation.
    rows=[]
    for name in ['R8','R44']:
        mod=v.field(name,100000)
        p=m.families(mod)
        x=v.X[:64]
        def predict():
            y,ok=m.inverse(x,p)
            assert ok.all()
            if name=='R8':return m.central(y,p)
            grid=np.linspace(-1.01,1.01,401)
            return m.slow(y,p,m.protection(grid[:,None]+1j*grid[None,:],p)[2],1000)<0
        v.old.rf(mod,x[:2],128,1)
        predict()
        for j in range(3):
            t=time.perf_counter()
            a=predict()
            u=time.perf_counter()
            b=v.old.rf(mod,x,128,1000)
            w=time.perf_counter()
            orig=v.old.survived(v.get('base',name,100000,64),1000)
            rows.append([name,j,u-t,w-u,(w-u)/(u-t),sum(orig!=(b[:,0]<0)),sum(orig!=a)])
    print(rows)
    pd.DataFrame(rows,columns='model repeat prediction_s RF_s ratio rf_mismatch prediction_mismatch'.split()).to_csv(D/'timing.csv',index=False)
if __name__=='__main__': audit()
