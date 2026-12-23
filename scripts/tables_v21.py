"""V21 paired estimates. Bootstrap resamples whole starts across all masses."""
from three_phase_trap.retention_v21 import *
import pandas as pd

def save(file,rows,cols):
    df = pd.DataFrame(rows,columns=cols.split())
    df.to_csv(D/(file+'.csv'),index=False)
    return df

def ci(y):
    v = np.mean(y)
    e = 1.96*np.std(y,ddof=1)/np.sqrt(len(y))
    return v,v-e,v+e

def prop(y):
    p,n = np.mean(y),len(y)
    a = 1.96**2/n
    c = (p+a/2)/(1+a)
    e = np.sqrt(a*(p*(1-p)+a/4))/(1+a)
    return p,c-e,c+e

def right(y):
    i = np.flatnonzero((y[:-1]>=.5)&(y[1:]<.5))
    if not len(i):
        return np.nan
    j = i[-1]
    return MS[j]*(MS[j+1]/MS[j])**((y[j]-.5)/(y[j]-y[j+1]))

def summarize():
    archive = verify_old()
    n = P['n']
    raw = {}
    trials = []
    fields = []
    for case,name,m,count in jobs():
        a = get(case,name,m,count)
        raw[case,name,m] = a
        x = initial(case,m)[:count]
        if alias(case,name,m)==case:
            trials.append(pd.DataFrame(dict(case=case,name=name,M=m,id=np.arange(count),
                phase=[phase_of(case,i) for i in range(count)],vx=x[:,1].real,vy=x[:,1].imag,
                exit_rf=a[:,0],peak=a[:,1],hidden=a[:,2])))
    pd.concat(trials).to_csv(D/'trials.csv',index=False)
    save('starts',np.c_[np.arange(len(X)),X.view(float),PHI],
         'id x_R y_R vx_OmegaR vy_OmegaR random_phi')
    for name,l in LAM.items():
        for case in ['base','peak','rms']:
            u = scale(name,case)*old.C['peak_V']
            f = 4*old.H['sine'][4][0]*u/old.C['radius_m']
            b = l*BETA
            fields.append([case,name,l,u,f,b,f*(1+b),f*np.hypot(1,b),f*(1-b)])
    save('fields',fields,'case name lambda U_V E4 b peak_V_m rms_V_m minimum_V_m')
    radii = np.linspace(0,1,101)
    save('radial_field',[[r,r**3,BETA*r**7,BETA*r**4,BETA**2*r**8] for r in radii],
         'rho E4_normalized E8_normalized ratio squared_ratio')
    r = abs(X[:n,0])
    rows=[]; contrasts=[]; bands=[]; radial=[]; paired=[]; checks_out=[]; disputes=[]
    w = np.random.default_rng(P['seed']+1).multinomial(n,np.full(n,1/n),size=P['bootstrap']).T/n
    for t in P['horizons']:
        Y = {k:old.survived(a,t).astype(int) for k,a in raw.items()}
        for name in TRIO:
            for m in KEYS:
                Y['phase_mean',name,m] = np.mean([Y[f'p{j}',name,m] for j in range(P['phase_count'])],axis=0)
        for (case,name,m),v in list(Y.items()):
            count = min(n,len(v))
            y = v[:count]
            d = y-Y[case,'R4',m][:count]
            rows.append([case,name,m,t,count,y.sum(),*(ci(y) if case=='phase_mean' else prop(y)),*ci(d)])
            if m==50000:
                for group,start,stop in [('primary',0,count),('replica',n,2*n),('all',0,2*n)]:
                    if stop>len(v):
                        continue
                    def contrast(k):
                        return (Y[case,k,50000]-Y[case,k,200000])[start:stop]
                    c = contrast(name)
                    contrasts.append([case,name,t,group,len(c),*ci(c),abs(c.mean()),*ci(c-contrast('R4'))])
            if case=='base' and m in KEYS and name!='R4':
                ref = Y[case,'R4',m][:n]
                for j in range(3):
                    mask = np.floor(3*(r/old.C['rmax'])**2)==j
                    radial.append([name,m,t,j,mask.sum(),ref[mask].mean(),y[mask].mean(),*ci(d[mask]),
                                   sum(d[mask]>0),sum(d[mask]<0)])
                if t==max(P['horizons']):
                    for sign,keeper in [(1,name),(-1,'R4')]:
                        ix = d==sign
                        peak = raw[case,keeper,m][:n,1][ix]
                        paired.append([name,m,sign,ix.sum(),sum(peak>=.8),sum(r[ix]>=.8),
                                       np.median(peak) if len(peak) else np.nan])
        for name,l in LAM.items():
            mat = np.stack([Y['base',name,m][:n] for m in MS])
            s = mat.mean(1)
            boot = np.array([right(row) for row in (mat@w).T])
            if l==0:
                base = boot
                base_m = right(s)
            bands.append([name,l,t,*[s[list(MS).index(m)] for m in KEYS],s.max(),MS[s.argmax()],
                          right(s),*np.nanquantile(boot,[.025,.975]),right(s)-base_m,
                          *np.nanquantile(boot-base,[.025,.975]),np.isfinite(boot).sum()])
        for case,name,m in checks():
            nn = P['fine_n']
            a = raw[case,name,m][:nn]
            b = get(case,name,m,nn,P['fine_steps'])
            k,u = old.survived(a,t),old.survived(b,t)
            checks_out.append([case,name,m,t,nn,k.mean(),u.mean(),sum(k!=u)])
            for i in np.flatnonzero(k!=u):
                disputes.append([case,name,m,t,i,a[i,0],b[i,0]])
    save('survival',rows,'case name M T n sum S lo hi delta lo_delta hi_delta')
    save('contrast',contrasts,'case name T group n C lo hi absolute delta lo_delta hi_delta')
    save('lambda',bands,'name lambda T S50 S100 S141 S200 max_S max_M right lo hi shift lo_shift hi_shift valid')
    save('radial_loss',radial,'name M T bin n S4 S delta lo hi gain loss')
    save('switches',paired,'name M sign n kept_peak_ge80 start_ge80 median_kept_peak')
    save('convergence',checks_out,'case name M T n S128 S256 disagree')
    save('disputed',disputes,'case name M T id t128 t256')
    (D/'V20_manifest.sha256').write_text(archive+'  ../mass_dependent_retention_v20/SHA256.json\n')

if __name__=='__main__':
    summarize()
