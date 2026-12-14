import pandas as pd,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parents[1]/'data';l=pd.read_csv(D/'linear_quad_summary.csv')
for name,focus in [('final_summary',False),('focus_summary',True)]:
 f=pd.read_csv(D/f'{name}.csv');q=l[l.focus==focus].set_index('id');
 for order in ['O3','O4']:
  x=f[order+'_chi_fallback'].copy();acc=f[order+'_chi_fallback_acc_lower'].copy();sel=f.id.isin(q.index);x.loc[sel]=f.loc[sel,'id'].map(q.linear256);acc.loc[sel]=100-f.loc[sel,'id'].map(q.fateRF_linear256);f[order+'_hybrid']=x;f[order+'_hybrid_err']=x-f.rf;f[order+'_hybrid_acc']=acc
 f.to_csv(D/f'{name}.csv',index=False)
 for title,g in [('all',f),('V10 historical',f[f.source!='new']),*f.groupby('source')]:
  print(name,title,len(g),[(c,round(g[c].abs().mean(),3),round(g[c].abs().max(),3),int((g[c].abs()<=5).sum())) for c in ['V10slow_err','O3_hybrid_err','O4_hybrid_err']]);
print('linear max differences',l[['fate128_256','fateRF_linear256']].max().to_dict());print('linear all records',l.N.sum())
