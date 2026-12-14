from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).parent;f=pd.read_csv(P/'holdout_summary.csv');rows=[]
for p in (P/'holdout_dop32').glob('*.csv'):
 i=int(p.stem);a=pd.read_csv(p);b=pd.read_csv(P/f'holdout128/{i}.csv');assert len(a)==len(b)==512 and (a.status!=3).all();d={'id':i,'label':f.loc[f.id==i,'label'].iloc[0],'dop':100*(a.status==1).mean(),'yoshida':100*(b.status==1).mean(),'fate_disagree_pp':100*np.mean((a.status==1)!=(b.status==1))};d['delta_pp']=d['dop']-d['yoshida'];rows.append(d)
pd.DataFrame(rows).sort_values('id').to_csv(P/'integrator_control.csv',index=False)
