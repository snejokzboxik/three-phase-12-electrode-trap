import json,numpy as np,pandas as pd
from pathlib import Path
D=Path(__file__).resolve().parents[1]/'data';P=json.loads((D/'protocol.json').read_text());rows=[];scan=[]
for i in range(2):
 jobs=set()
 for r in P['rows']:
  if r['i']!=i:continue
  bs=sorted(set([0,3,6,9,12,15,r['old'],r['new'],r['micro']]))
  cnt={}
  for b in bs:
   a=pd.read_csv(D/f'e{i}/discovery64/{r["p"]}_{r["n"]}_{r["s"]}_{b}.csv');assert len(a)==256 and a.status.isin([0,1,2]).all();cnt[b]=int((a.status==1).sum());scan.append({**r,'b':b,'rf_pct':100*cnt[b]/256})
  best=max(bs,key=lambda b:(cnt[b],-b));rows.append({**r,'best':best})
  for b in set([0,r['old'],r['new'],r['micro'],best]):jobs.add((r['p'],r['n'],r['s'],b))
 np.savetxt(D/f'confirm_jobs_{i}.txt',sorted(jobs),fmt='%d')
(D/'selection.json').write_text(json.dumps(rows,indent=2));pd.DataFrame(scan).to_csv(D/'discovery.csv',index=False)
