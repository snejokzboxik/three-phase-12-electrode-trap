"""Tables for common physical starts. All intervals pointwise."""
from three_phase_trap.predict_v19 import *
import pandas as pd
import scipy, numba, matplotlib, platform, shutil
from scipy.stats import binomtest

grid=json.loads((OUT/'grid.json').read_text())
zoom=grid['zoom']
ms=np.unique(np.r_[MASSES,zoom])
names=C['spectra']
ts=C['periods']
N=512
def save(name,rows,cols):
    df=pd.DataFrame(rows,columns=cols.split())
    df.to_csv(OUT/(name+'.csv'),index=False)
    return df

def ci(a):
    d=np.mean(a)
    e=1.96*np.std(a,ddof=1)/np.sqrt(len(a))
    return [d,d-e,d+e]

def wilson(a):
    return list(binomtest(int(a.sum()),len(a)).proportion_ci(method='wilson'))

def crossing(s,level):
    # Rightmost downward crossing in log mass. No extrapolation.
    ix=np.flatnonzero((s[:-1]>=level)&(s[1:]<level))
    if not len(ix):
        return np.nan
    i=ix[-1]
    return ms[i]*(ms[i+1]/ms[i])**((level-s[i])/(s[i+1]-s[i]))

def intervals(s,level):
    idx=np.flatnonzero(s>=level)
    if not len(idx):
        return 'none'
    return ' | '.join(f'{ms[g[0]]:.6f}..{ms[g[-1]]:.6f}' for g in np.split(idx,np.where(np.diff(idx)>1)[0]+1))

def tables():
    x=starts(1024)
    save('starts',np.c_[np.arange(len(x)),x.view(float),np.zeros(len(x))],'id x_R y_R vx_OmegaR vy_OmegaR phase')
    summary=[]; raw=[]; metrics=[]; bands=[]; contrasts=[]; effects=[]; params=[]
    data={}
    for b in (False,True):
        mode='B' if b else 'A'
        for name in names:
            for m in ms:
                actual=REF if b else m
                special=b and name=='S44'
                a=scan(name,actual,N,special,128)
                y=predict(name,actual,N,special)
                mod=model(name,m,b)
                params.append([mode,name,m,m*atomic_mass/elementary_charge,voltage(name,m,b),mod.coupling,actual,special])
                if not b or (special and m==REF):
                    raw.append(pd.DataFrame(dict(mode=mode,name=name,M=m,id=np.arange(N),exit_rf=a[:,0],peak_node=a[:,1],hidden=a[:,2],prediction=y)))
                for t in ts:
                    k=survived(a,t)
                    data[mode,name,m,t]=k.astype(int)
                    summary.append([mode,name,m,t,N,k.sum(),k.mean(),*wilson(k)])
                    valid=y!=-2
                    pred=(y==-1)|(y>t)
                    d=(pred[valid].astype(int)-k[valid].astype(int))
                    low=pred.sum()/N-k.mean()
                    high=low+(~valid).mean()
                    metrics.append([mode,name,m,t,valid.sum(),pred[valid].mean(),k[valid].mean(),sum(d==1),sum(d==-1),100*d.mean(),100*abs(d.mean()),100*max(0,low,-high),100*max(abs(low),abs(high))])
            for t in ts:
                for l,r in [(50000,200000),(25000,400000),(zoom[0],zoom[-1])]:
                    diff=data[mode,name,l,t]-data[mode,name,r,t]
                    base=data[mode,'R4',l,t]-data[mode,'R4',r,t]
                    contrasts.append([mode,name,t,l,r,*ci(diff),abs(diff.mean()),*ci(diff-base)])
                for m in ms:
                    effects.append([mode,name,t,m,*ci(data[mode,name,m,t]-data[mode,'R4',m,t])])
                mat=np.stack([data[mode,name,m,t] for m in ms])
                s=mat.mean(1)
                rng=np.random.default_rng(C['seed']+1)
                boot=mat@rng.multinomial(N,np.full(N,1/N),size=1000).T/N
                draws=np.array([crossing(row,.5) for row in boot.T])
                valid=draws[np.isfinite(draws)]
                limits=np.quantile(valid,[.025,.975]) if len(valid)>=950 and np.isfinite(crossing(s,.5)) else [np.nan,np.nan]
                bands.append([mode,name,t,ms[s.argmax()],s.max(),*[intervals(s,h) for h in C['thresholds']],crossing(s,.5),*limits,len(valid),'undefined' if s.max()<.9 or np.any(np.diff(s)>0) or s.min()>.1 else crossing(s,.1)-crossing(s,.9)])
    save('parameters',params,'mode name M kg_C U_peak_V kappa source_M source_B')
    save('survival',summary,'mode name M T N retained S lo hi')
    save('contrasts',contrasts,'mode name T M1 M2 signed lo hi absolute change_vs_R4 change_lo change_hi')
    save('effects',effects,'mode name T M signed lo hi')
    save('bands',bands,'mode name T peak_M peak_S above85 above90 above95 M50 lo hi valid_boot width90_10')
    df=save('accuracy',metrics,'mode name M T covered predicted RF_covered false_keep false_loss bias_pp abs_pp min_abs_pp max_abs_pp')
    df[(df['mode']=='A')&df.M.isin(MASSES)].groupby(['name','T']).agg({'abs_pp':'mean','bias_pp':'mean','false_keep':'sum','false_loss':'sum','covered':'sum','min_abs_pp':'mean','max_abs_pp':'mean'}).to_csv(OUT/'mae.csv')
    pd.concat(raw).to_csv(OUT/'trials.csv',index=False)
    save('spectra',[[name,k,c.real,c.imag,s.real,s.imag] for name in names for mod in [model(name,REF)] for k,(c,s) in enumerate(zip(mod.cosine,mod.sine)) if c or s],'name k C_re C_im S_re S_im')
    for f in [CFG,FEM,ROOT/'configs/production_v20.toml']:
        shutil.copyfile(f,OUT/f.name)
    (OUT/'versions.json').write_text(json.dumps({'python':platform.python_version(),**{p.__name__:p.__version__ for p in [np,scipy,pd,numba,matplotlib]}},indent=2))

def validation():
    rows=[]; disputed=[]; bigger={}
    for name in ['R4','R44']:
        for m in grid['keys']:
            a=scan(name,m,1024,steps=128)
            for t in ts:
                k=survived(a,t)
                bigger[name,m,t]=k.astype(int)
                for h in (64,256):
                    b=scan(name,m,N,steps=h)
                    u=survived(b,t)
                    for i in np.flatnonzero(k[:N]!=u):
                        disputed.append([name,m,t,h,i,a[i,0],b[i,0]])
                    rows.append([name,m,t,h,*[k[:j].mean() for j in (64,128,256,512,1024)],*wilson(k),u.mean(),sum(k[:N]!=u),sum(b[:,2])])
    save('validation',rows,'name M T steps S64 S128 S256 S512 S1024 lo1024 hi1024 S_other disagreements hidden_other')
    save('disputes',disputed,'name M T steps id exit128 exit_other')
    save('expanded',[[t,l,r,start,*ci((bigger['R44',l,t]-bigger['R44',r,t]-bigger['R4',l,t]+bigger['R4',r,t])[start:])] for t in ts for l,r in [(50000,200000),(zoom[0],zoom[-1])] for start in [0,512]],'T M1 M2 first_id change lo hi')

if __name__=='__main__':
    tables()
    validation()

