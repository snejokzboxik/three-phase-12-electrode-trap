import json,csv,hashlib,math
from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).resolve().parents[1];D=P/'data';cfg=json.loads((D/'protocol.json').read_text());rr=cfg['rows'];f=pd.read_csv(D/'final_summary.csv');focus=pd.read_csv(D/'focus_summary.csv');assert len(rr)==len(f)==170 and len(focus)==8;assert f.id.tolist()==[r["id"] for r in rr] and f.id.is_unique;assert np.all(f.N==512) and np.all(focus.N==2048)
raw={};errors=0
for folder,expected in [('rf_history',66560-12288),('rf_mixed',12288),('rf64',20480),('rf128',8192),('rf_dop',8192),('focus_rf64',16384),('focus_rf128',16384)]:
 n=0
 for p in (D/folder).glob('*.csv'):
  a=pd.read_csv(p);assert np.array_equal(a.id,np.arange(len(a)));assert set(a.status)<=set(range(4));errors+=int((a.status==3).sum());n+=len(a)
 assert n==expected,(folder,n,expected);raw[folder]=n
assert errors==0
slow={}
for prefix in ['slow','higher']:
 for s,n0 in [('history',54272),('mixed',12288),('new',20480),('control',8192),('focus',16384)]:
  folder=f'focus_{prefix}' if s=='focus' else f'{prefix}_{s}';n=0
  for p in (D/folder).glob('*.csv'):
   a=pd.read_csv(p);assert np.array_equal(a.id,np.arange(len(a)));n+=len(a)
   names=['V10slow','ellipse_chi','ellipse_floq','ellipse_only','higher_chi','higher_floq','higher_only'] if prefix=='slow' else ['O3_chi','O3_floq','O3_only','O4_chi','O4_floq','O4_only']
   assert all(set(a[k])<={-1,0,1} for k in names)
  assert n==n0,(folder,n,n0);slow[folder]=n
for col in ['V10slow','O3_hybrid','O4_hybrid']:
 assert np.allclose(f[col]-f.rf,f[col+'_err']);assert f[col].between(0,100).all()
q=pd.read_csv(D/'linear_quad_summary.csv');assert q.N.sum()==8192 and (q.fateRF_linear256==0).all() and (q.fate128_256==0).all()
controls=pd.read_csv(D/'convergence.csv');assert len(controls)==16;assert len(list((P/'figures').glob('*.pdf')))==6;theory=json.loads((D/'theory_validation.json').read_text());assert theory['max_residuals']['a4_mean']<1e-14
out=dict(passed=True,cases=len(f),focus_cases=len(focus),rf_records=raw,RF_total=sum(raw.values()),RF_new=sum(raw.values())-66560,RF_numerical_errors=errors,slow_records=slow,slow_model_attempts=2*sum(slow.values()),linear_states=int(q.N.sum()),mean_abs_error_pp={c:float(f[c+'_err'].abs().mean()) for c in ['V10slow','O3_hybrid','O4_hybrid']},note='Completeness and arithmetic only, not a proof of model correctness, asymptotic remainder, or literature priority. Benchmark excluded from campaign totals.')
(P/'audit.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
