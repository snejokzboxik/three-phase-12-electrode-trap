import sys,json, numpy as np,pandas as pd
from pathlib import Path
from model import *
P=Path(__file__).resolve().parents[1];D=P/'data'; S=P/'provenance';
def read_data(protocol,starts,rf,only_ids=None,horizon=None):
 rows=json.loads(protocol.read_text())['rows']; ss=np.loadtxt(starts); out=[]
 for r in rows:
  i=r['id'];
  if only_ids is not None and i not in only_ids: continue
  if sum(abs(complex(a,b))>1e-14 for k,a,b,c,d in r['terms'])>1 or sum(abs(complex(c,d))>1e-14 for k,a,b,c,d in r['terms'])>1:continue
  q=pd.read_csv(rf/f'{i}.csv');assert len(q)==len(ss) and (q.status!=3).all() and np.array_equal(q.id,np.arange(len(q)));y=(q.status==1).to_numpy() if horizon is None else ((q.status==1)|( (q.status==0)&(q.exit_rf>horizon))).to_numpy()
  out.append((r,y,radial_features(r,ss),radial_features(r,ss,True)))
 return out

def metrics(data,cfg):
 rr=[]
 for r,y,a,b in data:
  p=prediction(b if cfg['correct'] else a,cfg['variant'],cfg['theta'],cfg['lam']); rr.append(dict(id=r['id'],label=r['label'],rf=100*y.mean(),pred=100*p.mean(),error=100*(p.mean()-y.mean()),acc=100*(p==y).mean(),false_protected=100*(p&~y).mean(),false_unprotected=100*(~p&y).mean()))
 return pd.DataFrame(rr)
def mae(data,cfg):return metrics(data,cfg).error.abs().mean()

def candidates():
 for correct in (False,True):
  for variant in ('constant','muinc','vinc','bothinc','taninc'):
   for theta in np.arange(.10,.301,.01):
    for lam in ([0.] if variant=='constant' else [.25,.5,1.,2.]):yield dict(correct=correct,variant=variant,theta=round(theta,3),lam=lam)
BASE=dict(correct=False,variant='constant',theta=.244,lam=0.)
if __name__=='__main__':
 train=read_data(S/'v10_protocol.json',S/'v10_starts.txt',S/'v10_rf128',set(range(80)))
 # Grid selection restricted to calibration RF; no cross-validation.
 grid=list(candidates()); vals=[]
 for cfg in grid:
  v=mae(train,cfg);vals.append({**cfg,'MAE':v})
 tab=pd.DataFrame(vals).sort_values('MAE');tab.to_csv(D/'calibration_grid.csv',index=False)
 # choose best family on calibration only; retain retuned constant and parameter-free comparisons
 best={k:tab.iloc[0][k].item() if hasattr(tab.iloc[0][k],'item') else tab.iloc[0][k] for k in BASE}
 def choose(mask):
  s=tab[mask].iloc[0];return {k:s[k].item() if hasattr(s[k],'item') else s[k] for k in BASE}
 cfgs={'V10':BASE,'retuned_constant':choose((tab.variant=='constant')&~tab.correct),'best':best,'dynamic_only':choose((tab.variant!='constant')&~tab.correct),'primitive_only':{**BASE,'correct':True},'fixed_excursion':{**BASE,'variant':'bothinc','lam':1.}}
 (D/'frozen_models.json').write_text(json.dumps(cfgs,indent=2)); print(json.dumps(cfgs,indent=2));
 for name,cfg in cfgs.items():print(name,mae(train,cfg));
