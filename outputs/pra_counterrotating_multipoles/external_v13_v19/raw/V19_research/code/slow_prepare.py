import json,struct,numpy as np
from pathlib import Path
from general import radial,features
P=Path(__file__).resolve().parents[1];D=P/'data';H=P/'provenance'
for ds,folder,p,st,T in [('v10',H/'v10','protocol.json','starts.txt',1000),('v10_holdout',H/'v10','protocol.json','starts_holdout.txt',1000),('mixed_external',H/'mixed_external','protocol.json','starts.txt',1000),('v17_long',H/'v17','protocol.json','starts.txt',5000),('new_mixed',D,'new_protocol.json','new_starts.txt',5000),('new_leading',D,'leading_protocol.json','new_starts.txt',5000)]:
 rows=[r for r in json.loads((folder/p).read_text())['rows'] if not radial(r)];path=D/'slow'/ds;path.mkdir(parents=True,exist_ok=True)
 (path/'starts.txt').write_bytes((folder/st).read_bytes());(path/'jobs.txt').write_text(''.join(' '.join(map(str,[r['id'],r['g'],r['eta'],r['phase'],len(r['terms']),*[x for t in r['terms'] for x in t]]))+'\n' for r in rows))
 for res in [401,201]:
  grid=path/f'grid{res}';grid.mkdir(exist_ok=True);x=np.linspace(-1.01,1.01,res);z=x[None,:]+1j*x[:,None]
  for r in rows:
   a=features(r,z)[3];(grid/f"{r['id']}.bin").write_bytes(struct.pack('i',res)+a.astype('float64').tobytes())
