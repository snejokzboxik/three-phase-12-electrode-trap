import json, numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from certificate import ROOT
D=ROOT/'data'; F=ROOT/'figures';F.mkdir(exist_ok=True)
labels={3:'(2,7)',5:'(2,9)',78:'Rotating 6',102:'FEM R',103:'FEM S',131:'(2,8)',147:'Mixed',167:'Standing 2'}
def read(folder,i):return pd.read_csv(D/folder/f'{i}.csv')
def survive(x,t):return (x.status==1)|((x.status==0)&(x.exit_rf>t))
def main():
    long=[]; controls=[]
    for i,name in labels.items():
        base=pd.read_csv(ROOT/f'provenance/v15_test256/{i}.csv').iloc[:256]
        for folder,n,T,steps in [('rf64',256,10000,64),('rf128',256,10000,128),('rf256',256,10000,256),('rf100k128',64,100000,128),('rf100k256',64,100000,256)]:
            x=read(folder,i); assert len(x)==n and (x.id==np.arange(n)).all() and set(x.status).issubset({0,1,2})
            for t in [1,10,100,1000,10000,100000]:
                if t<=T:long.append(dict(field=i,label=name,n=n,steps=steps,horizon=T,T=t,survived=int(survive(x,t).sum()),S=survive(x,t).mean()))
        for a,b,n,T in [('rf64','rf128',256,10000),('rf128','rf256',256,10000),('rf100k128','rf100k256',64,100000)]:
            x,y=read(a,i),read(b,i); controls.append(dict(field=i,label=name,n=n,T=T,method_a=a,method_b=b,disagreement=int((survive(x,T)!=survive(y,T)).sum()),delta_pp=100*(survive(y,T).mean()-survive(x,T).mean())))
        x=read('rf256',i); controls.append(dict(field=i,label=name,n=256,T=1000,method_a='V15_256',method_b='rf256',disagreement=int((survive(x,1000)!=(base.status==1)).sum()),delta_pp=100*(survive(x,1000).mean()-(base.status==1).mean())))
    ls=pd.DataFrame(long); ls.to_csv(D/'survival_summary.csv',index=False); cs=pd.DataFrame(controls);cs.to_csv(D/'convergence_summary.csv',index=False)
    cv=pd.read_csv(D/'cert_v10.csv'); q=pd.read_csv(D/'quad_certificate.csv'); sc=pd.read_csv(D/'cert_scaled.csv'); ref=[]
    for i in cv.field.unique():
        x=pd.read_csv(ROOT/f'provenance/v10_rf128/{i}.csv');x['field']=i;ref.append(x.rename(columns={'id':'start'}))
    ref=pd.concat(ref,ignore_index=True); assert len(ref)==len(cv); cv=cv.merge(ref,on=['field','start'],validate='one_to_one'); q=q.merge(ref,on=['field','start'],validate='one_to_one')
    s=[]
    for kind,x in [('corrected_energy',cv),('uncorrected_energy',cv.rename(columns={'cert_rf':'unused','plain_rf':'cert_rf'})),('quadrupole',q)]:
        for t in [0,1,10,100,1000]:
            cert=x.cert_rf>t; fail=cert&(x.status!=1)&(x.exit_rf<=t); s.append(dict(kind=kind,T=t,N=len(x),certified=int(cert.sum()),violations=int(fail.sum())))
    pd.DataFrame(s).to_csv(D/'certificate_coverage.csv',index=False)
    cfields=cv.groupby('field').agg(N=('start','size'),energy_max_rf=('cert_rf','max'),energy_cert_1=('cert_rf',lambda x:(x>1).sum()),energy_cert_10=('cert_rf',lambda x:(x>10).sum()),rf_retained=('status',lambda x:(x==1).sum())).reset_index();cfields.to_csv(D/'certificate_by_field.csv',index=False)
    checks=[]
    for folder,ids,idx,table,T in [('target128','target_start_ids.csv','v10_start',q,25000),('target256','target_start_ids.csv','v10_start',q,25000),('weak128','weak_start_ids.csv','long_start',sc[sc.scale==.03125],8000),('weak256','weak_start_ids.csv','long_start',sc[sc.scale==.03125],8000)]:
        for path in sorted((D/folder).glob('*.csv')):
            i=int(path.stem); r=pd.read_csv(path).merge(pd.read_csv(D/ids),on='id').rename(columns={idx:'start'});r['field']=i;r=r.merge(table[['field','start','cert_rf']],on=['field','start'],validate='one_to_one');r['folder']=folder;r['horizon']=T;r['violation']=(r.status!=1)&(r.exit_rf<r.cert_rf);checks.append(r)
    check=pd.concat(checks,ignore_index=True);check.to_csv(D/'target_checks.csv',index=False)
    # Plot 1: sample coverage for scaled fields (no inferential CI; scrambled Sobol sample).
    fig,ax=plt.subplots(figsize=(7,4.6));
    for t in [1,10,100,1000]:
        d=sc.groupby('scale').cert_rf.apply(lambda x:(x>t).mean()).sort_index();ax.plot(d.index,100*d.values,marker='o',label=f'>{t} RF')
    ax.set(xscale='log',xlabel='Common field-amplitude scaling',ylabel='Certified starts (%)',title='Corrected-energy certificate');ax.legend();ax.grid(alpha=.22);fig.tight_layout();fig.savefig(F/'Fig01_energy_coverage.png',dpi=180);fig.savefig(F/'Fig01_energy_coverage.pdf');plt.close(fig)
    # Plot 2: finite-time survival, full and long subset separately.
    fig,axs=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
    for ax,n,T,folder in [(axs[0],256,10000,'rf256'),(axs[1],64,100000,'rf100k256')]:
        for i,name in labels.items():
            x=read(folder,i); times=np.geomspace(1,T,350); S=np.array([survive(x,t).mean() for t in times]);ax.plot(times,S,label=name)
        ax.set(xscale='log',xlabel='RF periods',title=f'{n} starts per field');ax.grid(alpha=.22)
    axs[0].set_ylabel('Empirical survival fraction');axs[1].legend(fontsize=8,loc='best');fig.tight_layout();fig.savefig(F/'Fig02_survival.png',dpi=180);fig.savefig(F/'Fig02_survival.pdf');plt.close(fig)
    # Plot 3: horizon and numerical disagreement on the 64-start long cohort.
    fig,ax=plt.subplots(figsize=(8,4.5));a=ls[(ls.n==64)&(ls.steps==256)].pivot(index='label',columns='T',values='S').loc[list(labels.values())];a[[1000,10000,100000]].mul(100).plot.bar(ax=ax);ax.set(ylabel='Retained (%)',xlabel='',title='Same 64 starts at all horizons');ax.legend(title='RF periods');ax.tick_params(axis='x',rotation=30);fig.tight_layout();fig.savefig(F/'Fig03_late_losses.png',dpi=180);fig.savefig(F/'Fig03_late_losses.pdf');plt.close(fig)
    # Plot 4: maximum finite sufficient horizons by spectrum with rotating quadrupole.
    z=q[~q.pure].groupby('field').cert_rf.max();fig,ax=plt.subplots(figsize=(8,4.5));ax.bar(z.index.astype(str),z.values);ax.set(yscale='log',xlabel='V10 field ID',ylabel='Max certified RF periods',title='Exact leading quadrupole + bounded remainder');ax.axhline(1000,ls='--',color='black',lw=.8);ax.tick_params(axis='x',rotation=45);fig.tight_layout();fig.savefig(F/'Fig04_quadrupole.png',dpi=180);fig.savefig(F/'Fig04_quadrupole.pdf');plt.close(fig)
    local=pd.read_csv(D/'local_validation.csv');traj=pd.read_csv(D/'trajectory_validation.csv'); assert (local.R_norm<=local.R_bound).all() and (local.acc_norm<=local.acc_bound).all();assert (traj[['bound_violation','lab_bound_violation','energy_bound_violation']]<=1e-10).all().all();assert not check.violation.any(); assert not pd.DataFrame(s).violations.any(); assert len(cv)==39424 and len(q)==7680
    audit=dict(v10_cases=int(cv.field.nunique()),v10_rows=len(cv),scaled_rows=len(sc),quad_rows=len(q),quad_infinite=int(np.isinf(q.cert_rf).sum()),quad_finite_max_rf=float(q.loc[np.isfinite(q.cert_rf),'cert_rf'].max()),energy_max_rf=float(cv.cert_rf.max()),scaled_max_rf=float(sc.cert_rf.max()),primitive_max_error=float(local.primitive_err.max()),max_transform_error=float(traj.transform_max_err.max()),trajectory_checks=len(traj),local_checks=len(local),rf_attempts=3*8*256+2*8*64+2*4*8+2*8*8,rf_unknown=0,certificate_violations=int(check.violation.sum()),v10_certificate_violations=int(pd.DataFrame(s).violations.sum()),all_v15_baseline_match=bool((cs[cs.method_a=='V15_256'].disagreement==0).all()),long128_256_disagreement=int(cs[cs.method_a=='rf100k128'].disagreement.sum()))
    (ROOT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
