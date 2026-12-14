from pathlib import Path
import json,pandas as pd
out=Path(__file__).resolve().parent
repo=out.parents[1]
r=repo/'outputs/pra_counterrotating_multipoles/external_v13_v19'
d=pd.read_csv(out/'conditions.csv')
reg=pd.read_csv(r/'analysis/case_registry.csv')
protocols={(x.dataset,x.field):repo/x.protocol_path for x in reg.itertuples()}
records=[]
for row in d.itertuples():
 path=protocols.get((row.dataset,row.field),r/'raw/V18_research/data/new_protocol.json')
 spec=next(s for s in json.loads(path.read_text(encoding="utf-8"))['rows'] if s['id']==row.field)
 records.append(dict(dataset=row.dataset,field=row.field,T=row.T,starts=row.n,g=spec['g'],eta=spec['eta'],phase_rad=spec['phase'],terms=json.dumps(spec['terms']),protocol=path.relative_to(repo).as_posix()))
pd.DataFrame(records).to_csv(out/'spectra.csv',index=False)
assert len(records)==284
for fn in ['V5_transfer_cases','V17_late_losses_same_64','numerical_controls','V19_metrics_recomputed','V18_metrics_recomputed']:
 (out/(fn+'.csv')).write_bytes((r/'analysis'/(fn+'.csv')).read_bytes())
z=pd.read_csv(r/'raw/V18_research/data/individual.csv')
s1=z[z.dataset=='new_fields_1000'].sort_values(['field','start'])
s5=z[z.dataset=='new_fields_5000'].sort_values(['field','start'])
assert (s1[['field','start','best']].values==s5[['field','start','best']].values).all()
assert (s1.RF.values>=s5.RF.values).all()
print('Late losses by forecast',s1[s1.RF.values>s5.RF.values].groupby('best').size())

