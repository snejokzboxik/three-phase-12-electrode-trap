"""Check paired ablations, physical units and archive identities."""
from theory_sources import cache,base
from three_phase_trap import retention_v21 as v
import pandas as pd
import numpy as np
from scipy.constants import atomic_mass,elementary_charge
from scipy.stats import t
d=base/'outputs/unified_retention_theory_audit'
l=cache/'outputs/long_time_confinement/v1'
a=cache/'outputs/octupole_comparison_home/physical_verification_v10'
p=pd.read_csv(l/'individual_outcomes/ablation_h50_cap16_N1000.csv')
assert len(p)==8192 and set(p.status)=={'retained','escaped'}
q=p.assign(y=(p.status=='retained').astype(int)).pivot(index=['replicate','id'],columns=['scheme','variant'],values='y')
assert q.shape==(1024,8) and not q.isna().any().any()
rows=[]
for name in ['R','S']:
    for new,old in [('full','n4'),('n4n8','n4'),('full','no8'),('full','n4n8')]:
        z=q[name,new]-q[name,old]
        means=z.groupby(level=0).mean()
        rows.append([name,new,old,q[name,new].sum(),q[name,old].sum(),sum(z>0),sum(z<0),100*z.mean(),100*t.ppf(.975,3)*means.sem()])
df=pd.DataFrame(rows,columns='scheme new reference n_new n_ref gained lost delta_pp half95_pp'.split())
df.to_csv(d/'paired.csv',index=False)
print(df.to_string(index=False))
f=pd.read_csv(a/'data/p4_harmonics/native_p4_pseudopotential_cross_m4_m8.csv')
f=f[(f.mesh_um==50)&(f.radius_mm==8)]
for tag,lab in [('R','rotating'),('S','standing')]:
    s=f['psi_'+lab+'_direct_P4_eV']
    print('P4',tag,len(s),s.min(),s.max(),s.mean(),s.std(ddof=0)/s.mean())
print('Emax V20 eV',.5*1e5*atomic_mass*(2*np.pi*1e5*.008*4*v.old.H['sine'][4][0]*v.old.model('R4',1e5).coupling)**2*1.2/elementary_charge)
x=pd.read_csv(d/'transfer.csv')
x['mae']=abs(x.bias_pp)
x['series']=np.where(x['case'].str.fullmatch('p[0-7]'),'phase8',x['case'])
y=x.groupby(['series','name']).agg(cells=('M','size'),MAE=('mae','mean'),bias=('bias_pp','mean'),FP=('FP','sum'),FN=('FN','sum'),covered=('valid','sum'),n=('n','sum'))
y.to_csv(d/'transfer_groups.csv')
print(y.loc['base'])
print(pd.read_csv(d/'profiles.csv').query('rho==0.8').round(5))
