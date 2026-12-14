import pandas as pd,numpy as np, pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=pathlib.Path(__file__).resolve().parents[1];D=P/'data';F=P/'figures';F.mkdir(exist_ok=True)
ids=[3,131,5,78,102,103,147,167];labels=['(2,7)','(2,8)','(2,9)','Rotating 6','FEM R','FEM S','Mixed spectrum','Standing 2'];rows=[];cells=[]
for i,l in zip(ids,labels):
 ref=pd.read_csv(D/'rf256'/f'{i}.csv'); y=ref.status==1
 for s in ['rf16','rf32','rf64','rf128','rf256','map_3_4','map_4_2','map_4_4','map_4_8','map_4_16']:
  b=pd.read_csv(D/s/f'{i}.csv'); assert np.array_equal(ref.id,b.id);p=b.status==1;u=b.status==3
  rows.append(dict(id=i,label=l,method=s,N=len(y),retained_pct=100*p.mean(),unknown_pct=100*u.mean(),rf256_pct=100*y.mean(),signed_error_pp=100*(p.mean()-y.mean()),agreement_lower_pct=100*((p==y)&~u).mean()))
 if i in (3,131,5,78):
  ref=pd.read_csv(P/'provenance'/f'V11_RF128_{i}.csv').iloc[:512];y=ref.status==1
  for mode in [0,1]:
   x=pd.read_csv(D/f'out_{i}_65_32_512_0_8_{mode}.csv');p=x.status==1;u=x.status==3
   cells.append(dict(id=i,label=l,model=['mean force','averaged Lagrangian'][mode],N=len(y),rf_pct=100*y.mean(),retained_pct=100*p.mean(),unknown_pct=100*u.mean(),error_pp=100*(p.mean()-y.mean())))
a=pd.DataFrame(rows);a.to_csv(D/'comparison.csv',index=False);b=pd.DataFrame(cells);b.to_csv(D/'cell_comparison.csv',index=False)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
fig,ax=plt.subplots(figsize=(7.6,3.8),layout='constrained');x=np.arange(4);w=.25;c=b[b.model=='averaged Lagrangian'];c0=b[b.model=='mean force'];ax.bar(x-w,c.rf_pct,w,label='Full RF (V11)',color='#444444');ax.bar(x,c0.retained_pct,w,label='Nonlinear cell: mean force',color='#56B4E9');ax.bar(x+w,c.retained_pct,w,label='Nonlinear cell: averaged action',color='#D55E00');ax.set_xticks(x,c.label);ax.set_ylabel('Retention (%)');ax.set_ylim(0,100);ax.legend(frameon=False,fontsize=8,ncol=2);ax.set_title('Nonlinear micromotion alone does not close the strong-field gap');
for ext in ['png','pdf']:fig.savefig(F/f'Fig01_cell_failure.{ext}',dpi=220);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4),layout='constrained');x=np.arange(8);w=.25;d=a[a.method=='map_4_4'];e=a[a.method=='map_4_16'];f=a[a.method=='rf128'];ax.bar(x-w,f.signed_error_pp,w,label='RF128 − RF256',color='#888888');ax.bar(x,d.signed_error_pp,w,label='Map 4 × 4',color='#56B4E9');ax.bar(x+w,e.signed_error_pp,w,label='Map 4 × 16',color='#0072B2');ax.axhline(0,color='k',lw=.6);ax.set_xticks(x,labels,rotation=25,ha='right');ax.set_ylabel('Retention difference (percentage points)');ax.legend(frameon=False,fontsize=8);ax.set_title('Independent 1024-start numerical validation');
for ext in ['png','pdf']:fig.savefig(F/f'Fig02_map_validation.{ext}',dpi=220);plt.close(fig)
for s in ['rf128','rf32','map_4_4','map_4_8','map_4_16']:
 d=a[a.method==s];print(s,'MAE all',abs(d.signed_error_pp).mean(),'MAE focus',abs(d.signed_error_pp.iloc[:4]).mean(),'max',abs(d.signed_error_pp).max(),'agreement',d.agreement_lower_pct.mean())
