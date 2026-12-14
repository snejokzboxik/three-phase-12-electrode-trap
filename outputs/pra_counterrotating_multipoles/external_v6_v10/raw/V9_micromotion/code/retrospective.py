from pathlib import Path
import numpy as np,pandas as pd,json,hashlib
from model import *
D=Path(__file__).resolve().parents[1]/'data';P=D.parent/'provenance';ROOT=D.parent.parent
# Store source records in compressed lossless arrays, and explicit source filenames/hash for independent auditing.
meta=[]; arrays={}; starts={}
def add(version,e,folder,p,n,s,b,src,stsrc):
 if not src.is_file():raise FileNotFoundError(src)
 a=pd.read_csv(src);st=np.loadtxt(stsrc);assert len(a)==len(st) and np.array_equal(a.id,np.arange(len(st))) and a.status.isin([0,1,2]).all()
 key=f'{version}_{e}_{folder}_{p}_{n}_{s}_{b}'.replace('.','d');sk=f'{version}_{e}_{folder}'.replace('.','d')
 if sk not in starts:starts[sk]=st
 arrays[key]=a.status.to_numpy(np.uint8)
 meta.append(dict(version=version,eta=e,folder=folder,p=p,n=n,s=s,scale=[.5,1,2][s],b=b,key=key,starts_key=sk,source=str(src.relative_to(ROOT)),sha256=hashlib.sha256(src.read_bytes()).hexdigest(),starts_source=str(stsrc.relative_to(ROOT)),starts_sha256=hashlib.sha256(stsrc.read_bytes()).hexdigest()))
if __name__=='__main__':
 import sys
 if '--collect' in sys.argv:
  V=ROOT/'V6_scan/data'; x=pd.read_csv(V/'scan_summary.csv')
  for r in x.itertuples():
   p,n,s,b=int(r.p),int(r.n),[.5,1,2].index(r.scale),round(r.beta*10);nn=(3 if p==2 else 8 if p==4 else n) if b==0 else n
   add('V6',1.,'scan',p,n,s,b,V/f'rf128/{p}_{nn}_{s}_{b}.csv',V/'starts.txt')
  V=ROOT/'V7_external/data';x=pd.read_csv(V/'scan_summary.csv')
  for r in x.itertuples():
   p,n,s,b=int(r.p),int(r.n),[.5,1,2].index(r.scale),round(r.beta*10);nn=8 if p==5 and b==0 else n;es='025' if r.eta==.25 else '2'
   add('V7',r.eta,'scan',p,n,s,b,V/f'eta{es}/rf128/{p}_{nn}_{s}_{b}.csv',V/f'starts_eta{es}.txt')
  V=ROOT/'V8_energy_rule/data';x=pd.read_csv(V/'discovery.csv')
  for r in x.itertuples():
   i=[.5,1.5].index(r.eta);p,n,s,b=int(r.p),int(r.n),int(r.s),int(r.b)
   add('V8',r.eta,'scan',p,n,s,b,V/f'e{i}/discovery128/{p}_{n}_{s}_{b}.csv',V/f'discovery_{i}.txt')
  for version in ['V6','V7','V8']:
   V=ROOT/{'V6':'V6_scan','V7':'V7_external','V8':'V8_energy_rule'}[version]/'data'
   if version=='V6':
    for f in (V/'holdout128').glob('*.csv'):
     p,n,s,b=map(int,f.stem.split('_'));add(version,1.,'holdout',p,n,s,b,f,V/'holdout_starts.txt')
   elif version=='V7':
    for es,e in [('025',.25),('2',2.)]:
     for f in (V/f'eta{es}/confirm128').glob('*.csv'):
      p,n,s,b=map(int,f.stem.split('_'));add(version,e,'holdout',p,n,s,b,f,V/f'confirm_starts_eta{es}.txt')
   else:
    for i,e in enumerate([.5,1.5]):
     for f in (V/f'e{i}/confirm128').glob('*.csv'):
      p,n,s,b=map(int,f.stem.split('_'));add(version,e,'holdout',p,n,s,b,f,V/f'confirm_{i}.txt')
  pd.DataFrame(meta).to_csv(P/'retrospective_manifest.csv',index=False);np.savez_compressed(P/'retrospective_labels.npz',**arrays,**starts)
 meta=pd.read_csv(P/'retrospective_manifest.csv');npz=np.load(P/'retrospective_labels.npz');out=[]
 for r in meta.itertuples():
  p,n,g,b,eta=r.p,r.n,G*r.scale,r.b/10,r.eta;st=npz[r.starts_key];ok=npz[r.key]==1;d=dict(version=r.version,eta=eta,folder=r.folder,p=p,n=n,s=r.s,scale=r.scale,b=r.b,N=len(st),a=aperture(p,n,g,b),rf_pct=100*ok.mean())
  for name,c in [('plain',False),('micro',True)]:
   pred=classify(st,p,n,g,b,c);d.update({f'{name}_quad_pct':100*measure(p,n,g,b,eta,correct=c),f'{name}_sample_pct':100*pred.mean(),f'{name}_false_safe':int((pred&~ok).sum()),f'{name}_false_loss':int((~pred&ok).sum()),f'{name}_accuracy_pct':100*(pred==ok).mean()})
  out.append(d)
 a=pd.DataFrame(out);a.to_csv(D/'retrospective.csv',index=False);scores=[]
 for (v,f),z in a.groupby(['version','folder']):
  for name in ['plain','micro']:
   scores.append(dict(version=v,folder=f,model=name,cells=len(z),mae_quad_pp=(z[f'{name}_quad_pct']-z.rf_pct).abs().mean(),bias_pp=(z[f'{name}_quad_pct']-z.rf_pct).mean(),mae_sample_pp=(z[f'{name}_sample_pct']-z.rf_pct).abs().mean(),accuracy_pct=z[f'{name}_accuracy_pct'].mean(),false_safe=z[f'{name}_false_safe'].sum(),false_loss=z[f'{name}_false_loss'].sum()))
 pd.DataFrame(scores).to_csv(D/'retrospective_metrics.csv',index=False);print(pd.DataFrame(scores).to_string(index=False))
