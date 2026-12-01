import numpy as np,pandas as pd,time
from dop853_numba import run
co=np.load('../geometry_mechanism_v2/coeff.npy');s=pd.read_csv('starts.csv').values[:1024];t=time.time();rows=[]
for i in [28,29,30,31,34,35]:
 a=run(s,np.r_[co[i],1.,0.],16,2e-10,2e-12);d=pd.DataFrame(a,columns=['status','exit_rf','accepted_steps','rejected_steps','dense_checks','last_completed_RF']);d.insert(0,'id',np.arange(len(d)));d.insert(0,'case',i);rows.append(d);print(i,d.status.value_counts().to_dict(),time.time()-t,flush=True)
pd.concat(rows).to_csv('dop_ablation.csv',index=False)
