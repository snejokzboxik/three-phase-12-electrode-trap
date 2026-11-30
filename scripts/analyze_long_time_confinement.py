"""Checked tables and scientific figures for the focused manuscript.

Never pools scrambles as IID Bernoulli observations. Time points on a
survival curve are nested. Tail fits below are descriptive, without OLS CIs.
"""
from pathlib import Path
import sys,json,csv,math,hashlib,argparse
import numpy as np
from scipy.stats import t
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from run_long_time_confinement import models
BASE=ROOT/'outputs/long_time_confinement/v1';OUT=BASE/'analysis'
HORIZONS=np.array([1000.,3000.,10000.,30000.,100000.])

def writecsv(name,rows):
    if not rows:return
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def stats(values):
    x=np.asarray(values,float);mean=float(x.mean());hw=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/math.sqrt(len(x)))
    return dict(mean=mean,ci_low=mean-hw,ci_high=mean+hw,replicate_means=x.tolist())

def source_rows(protocol='matched',cap=32,N=100000):
    return list(csv.DictReader((BASE/f'source_archive/{protocol}_simd_s{cap}_n2048_N{N}.csv').open()))

def new_rows(study='matched',mesh=50,cap=16,N=100000,complete=True):
    folder=BASE/f'{study}_h{mesh}_cap{cap}_N{N}'
    if complete and not (folder/'completed.json').exists():raise RuntimeError(f'Incomplete run: {folder}')
    return [json.loads(p.read_text()) for p in sorted((folder/'trajectories').glob('*.json'))]

def indicator(row,N):
    # Numerical errors are not survivors and must be reported separately;
    # callers refuse them in a final aggregate.
    if row['status'] in ('numerical_error','2'):raise RuntimeError('Unresolved numerical event')
    tau=row.get('escape_RF',row.get('exit_rf'))
    if tau is not None and float(tau)>=0:return float(float(tau)>N+1e-7)
    if 'reached_RF' in row and row['reached_RF']<N-1e-7:raise RuntimeError('Censor before requested horizon')
    return 1.

def repvalues(rows,N,nrep=8):
    return np.array([np.mean([indicator(r,N) for r in rows if int(r['replicate'])==k]) for k in range(nrep)])

def summaries():
    allsum=[];contrasts=[];late=[]
    datasets=[('archive_equal',source_rows('equal')),('archive_matched',source_rows())]
    if (BASE/'matched_h50_cap16_N100000/completed.json').exists():datasets.append(('DOP853_matched',new_rows()))
    for label,rows in datasets:
        groups={s:sorted([r for r in rows if r['scheme']==s],key=lambda r:int(r['id'])) for s in 'RSD'}
        for s,rr in groups.items():
            assert len(rr)==2048 and [int(r['id']) for r in rr]==list(range(2048))
            previous=2048
            for N in HORIZONS:
                y=[indicator(r,N) for r in rr];count=int(sum(y));assert count<=previous;previous=count
                st=stats(repvalues(rr,N));allsum.append(dict(dataset=label,scheme=s,N_RF=int(N),n=2048,retained=count,**st))
            # Delete-one-scramble jackknife for conditional pooled late loss.
            early=np.array([sum(indicator(r,1000) for r in rr if int(r['replicate'])==k) for k in range(8)])
            last=np.array([sum(indicator(r,100000) for r in rr if int(r['replicate'])==k) for k in range(8)])
            loss=early-last;estimate=float(loss.sum()/early.sum())
            loo=(loss.sum()-loss)/(early.sum()-early)
            se=float(np.sqrt(7/8*np.sum((loo-loo.mean())**2)));hw=float(t.ppf(.975,7)*se)
            late.append(dict(dataset=label,scheme=s,at_1000=int(early.sum()),lost_after_1000=int(loss.sum()),conditional_loss=estimate,jackknife_se=se,ci_low=max(0.,estimate-hw),ci_high=min(1.,estimate+hw)))
        for N in [1000,100000]:
            for aa,bb in [('R','S'),('R','D'),('S','D')]:
                x=repvalues(groups[aa],N)-repvalues(groups[bb],N)
                discord=sum(indicator(a,N)!=indicator(b,N) for a,b in zip(groups[aa],groups[bb]))
                contrasts.append(dict(dataset=label,contrast=aa+'-'+bb,N_RF=N,n_pairs=2048,discordant=discord,**stats(x)))
    writecsv('survival.csv',allsum);writecsv('paired_contrasts.csv',contrasts);writecsv('late_losses.csv',late)
    return allsum,contrasts,late

def analytic_check():
    ms=models();r=ms['R'][0];s=ms['S'][0];c4=r.sine[4].real;c8=r.sine[8].real
    # Check convention against actual complex JSON-derived coefficients.
    convention=max(abs(r.cosine[4]-1j*c4),abs(r.cosine[8]+1j*c8),abs(r.sine[4].imag),abs(r.sine[8].imag))
    rng=np.random.default_rng(121112);points=rng.normal(size=(1024,2));points*=rng.uniform(.05,1.,size=(1024,1))/np.linalg.norm(points,axis=1)[:,None]
    errors={}
    for name,m in [('R',r),('S',s)]:
        cc=np.zeros(49,complex);ss=np.zeros(49,complex);cc[[4,8]]=m.cosine[[4,8]];ss[[4,8]]=m.sine[[4,8]]
        from dataclasses import replace
        two=replace(m,cosine=cc,sine=ss)
        rho=np.linalg.norm(points,axis=1);theta=np.arctan2(points[:,1],points[:,0]);a=4*c4*rho**3;b=8*c8*rho**7
        # K normalized to M Omega^2 R^2.
        predicted=r.coupling**2/2*(a*a+b*b+(2*a*b*np.cos(4*theta) if name=='S' else 0))
        actual=np.array([two.pseudopotential(xy) for xy in points]);errors[name]=float(np.max(abs(actual-predicted))/np.max(actual))
        assert errors[name]<1e-9
    assert convention<1e-9
    peak_rho=(3*c4/(14*c8))**.25
    peak_energy_eV=250*r.coupling/2*(4*c4*peak_rho**3-8*c8*peak_rho**7)**2
    value=dict(c4=c4,c8=c8,complex_convention_residual=convention,relative_max_errors=errors,
        standing_valley_barrier_radius_mm=8*peak_rho,standing_valley_barrier_eV=peak_energy_eV,
        field_ratio_at_aperture=2*abs(c8/c4),couplings={k:m.coupling for k,(m,_) in ms.items()})
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'analytic_check.json').write_text(json.dumps(value,indent=2)+'\n')
    return value

def ablation():
    rr=new_rows('ablation',N=1000);rows=[];pair=[]
    for variant in ['n4','n4n8','full','no8']:
        groups={s:sorted([r for r in rr if r['scheme']==s and r['variant']==variant],key=lambda r:r['id']) for s in 'RS'}
        for s,g in groups.items():
            assert len(g)==1024
            rows.append(dict(scheme=s,variant=variant,n=1024,retained=int(sum(indicator(r,1000) for r in g)),**stats(repvalues(g,1000,4))))
        pair.append(dict(variant=variant,contrast='R-S',**stats(repvalues(groups['R'],1000,4)-repvalues(groups['S'],1000,4))))
    writecsv('ablation.csv',rows);writecsv('ablation_paired.csv',pair)
    # Actual first-crossing angles from continuous-event states.
    exits=[dict(scheme=r['scheme'],variant=r['variant'],id=r['id'],exit_RF=r['escape_RF'],angle_rad=math.atan2(r['state'][1],r['state'][0]),radius=float(np.linalg.norm(r['state'][:2]))) for r in rr if r['status']=='escaped']
    assert max(abs(r['radius']-1) for r in exits)<1e-7
    writecsv('ablation_exit_angles.csv',exits)
    return rows,pair

def validation():
    if not (BASE/'matched_h50_cap16_N100000/completed.json').exists():return []
    primary={(r['scheme'],r['id']):r for r in new_rows()};result=[]
    for mesh,cap in [(50,64),(35,16)]:
        folder=BASE/f'validation_h{mesh}_cap{cap}_N100000'
        if not (folder/'completed.json').exists():continue
        rr=new_rows('validation',mesh=mesh,cap=cap)
        for s in 'RSD':
            g=[r for r in rr if r['scheme']==s]
            for N in HORIZONS:
                ref=[primary[(s,r['id'])] for r in g]
                result.append(dict(control=f'h{mesh}_cap{cap}',scheme=s,N_RF=int(N),n=len(g),retained=sum(indicator(r,N) for r in g),primary_retained=sum(indicator(r,N) for r in ref),discordant=sum(indicator(a,N)!=indicator(b,N) for a,b in zip(g,ref))))
    writecsv('long_validation.csv',result);return result

def tailfits(survival):
    results=[]
    for ds in sorted(set(r['dataset'] for r in survival)):
        for s in 'RSD':
            rr=sorted([r for r in survival if r['dataset']==ds and r['scheme']==s],key=lambda r:r['N_RF'])
            for start in [1000,3000]:
                selected=[r for r in rr if r['N_RF']>=start];x=np.array([r['N_RF']/1000 for r in selected]);ys=np.array([r['replicate_means'] for r in selected])
                for mode in ['exp_zero','power_zero','exp_plateau','power_plateau']:
                    params=[];rms=[];success=[];evaluations=[]
                    for omit in [-1,*range(8)]:
                        y=ys.mean(axis=1) if omit<0 else np.delete(ys,omit,axis=1).mean(axis=1)
                        plateau='plateau' in mode
                        def evaluate(p):
                            f,A,k=p if plateau else (0.,*p)
                            return f+A*(np.exp(-k*x) if mode.startswith('exp') else x**(-k))
                        x0=[max(0.,y[-1]-.001),max(.001,y[0]-y[-1]),.1] if plateau else [y[0],.01]
                        upper=[float(y[-1]),1.,10.] if plateau else [1.,10.]
                        lower=np.zeros(len(x0));lower[-1]=1e-12
                        fit=least_squares(lambda p:evaluate(p)-y,x0,bounds=(lower,upper),max_nfev=4000,ftol=1e-12,xtol=1e-12,gtol=1e-12)
                        params.append(fit.x);rms.append(float(np.sqrt(np.mean((evaluate(fit.x)-y)**2))));success.append(bool(fit.success));evaluations.append(int(fit.nfev))
                    best=params[0];fs=[p[0] for p in params] if plateau else [0.]*len(params)
                    results.append(dict(dataset=ds,scheme=s,fit_start_RF=start,model=mode,S_infinity=float(best[0]) if plateau else 0.,A=float(best[1] if plateau else best[0]),rate_or_exponent=float(best[-1]),RMSE_pp=100*rms[0],optimizer_success=success[0],optimizer_nfev=evaluations[0],unsuccessful_delete_one_fits=sum(not x for x in success[1:]),Sinf_delete_one_min=float(min(fs)),Sinf_delete_one_max=float(max(fs)),interval_interpretation='descriptive range; not a confidence interval; unconverged fits are candidate curves'))
    writecsv('tail_fits.csv',results)

def main():
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');a=p.parse_args()
    analytic_check();survival,_,_=summaries();tailfits(survival)
    if (BASE/'ablation_h50_cap16_N1000/completed.json').exists():ablation()
    validation()
    print('Checked tables:',OUT)

if __name__=='__main__':main()
