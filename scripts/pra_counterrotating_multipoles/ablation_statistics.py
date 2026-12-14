"""Paired scramble inference; unknown trajectories are never imputed."""
import math
import numpy as np
from scipy.stats import t
KNOWN={'retained','escaped','initial_exit'}
VALID=KNOWN|{'numerical_error'}


def paired_replicate(treatment,baseline):
    if not treatment or set(treatment)!=set(baseline):raise ValueError('Paired ID populations differ')
    if any(v not in VALID for v in list(treatment.values())+list(baseline.values())):raise ValueError('Unknown status encoding')
    m=len(treatment);rt=sum(v=='retained' for v in treatment.values());rb=sum(v=='retained' for v in baseline.values())
    ut=sum(v not in KNOWN for v in treatment.values());ub=sum(v not in KNOWN for v in baseline.values())
    unknown=sum(treatment[i] not in KNOWN or baseline[i] not in KNOWN for i in treatment)
    rescued=sum(treatment[i]=='retained' and baseline[i] in {'escaped','initial_exit'} for i in treatment)
    lost=sum(baseline[i]=='retained' and treatment[i] in {'escaped','initial_exit'} for i in treatment)
    return dict(points=m,retained_treatment=rt,retained_baseline=rb,unknown_treatment=ut,unknown_baseline=ub,
        unresolved_pairs=unknown,rescued=rescued,lost=lost,delta_pp=100*(rt-rb)/m if not unknown else None,
        delta_lower_pp=100*(rt-rb-ub)/m,delta_upper_pp=100*(rt+ut-rb)/m)


def summarize(replicates):
    if len(replicates)<2:raise ValueError('At least two independent scrambles needed')
    n=len(replicates);unknown=sum(r['unresolved_pairs'] for r in replicates)
    if not unknown:
        values=np.array([r['delta_pp'] for r in replicates],float);mean=float(values.mean());sd=float(values.std(ddof=1))
        critical=float(t.ppf(.975,n-1));half=critical*sd/math.sqrt(n);low,high=mean-half,mean+half
    else:mean=sd=critical=low=high=None
    return dict(points=sum(r['points'] for r in replicates),replicates=n,df=n-1,delta_pp=mean,CI95_low_pp=low,CI95_high_pp=high,
        scramble_SD_pp=sd,t_critical=critical,unresolved_pairs=unknown,
        delta_lower_pp=float(np.mean([r['delta_lower_pp'] for r in replicates])),
        delta_upper_pp=float(np.mean([r['delta_upper_pp'] for r in replicates])),
        rescued=sum(r['rescued'] for r in replicates),lost=sum(r['lost'] for r in replicates),
        unknown_policy='point estimate and CI withheld if any pair unresolved; worst-case retained bounds use every ID')
