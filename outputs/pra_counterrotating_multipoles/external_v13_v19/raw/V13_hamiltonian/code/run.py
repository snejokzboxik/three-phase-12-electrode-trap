import json,subprocess,time,sys
from pathlib import Path
D=Path(__file__).resolve().parents[1]/'data'; info=json.loads((D/'polynomial_audit.json').read_text()); N=int(sys.argv[1]); steps=int(sys.argv[2]); order=int(sys.argv[3]); eps=float(sys.argv[4]) if len(sys.argv)>4 else 1; offset=int(sys.argv[5]) if len(sys.argv)>5 else 0; periods=int(sys.argv[6]) if len(sys.argv)>6 else 1000
for d in info:
 i=d['id']; tag=f'{i}_N{N}_o{offset}_s{steps}_m{order}_e{eps:g}_T{periods}'; t=time.monotonic(); args=[f'/tmp/v13_{i}',steps,periods,order,N,offset,eps,d['n'],*d['a'],*d['b'],d['eta'],D/f'{i}_E_{steps}.txt',D/'starts_focus.txt',D/f'{tag}.csv'];r=subprocess.run(list(map(str,args)),check=True,capture_output=True,text=True); msg=f'{tag} {time.monotonic()-t:.4f}s {r.stdout.strip()}';print(msg,flush=True);open(D/'runtime.txt','a').write(msg+'\n')
