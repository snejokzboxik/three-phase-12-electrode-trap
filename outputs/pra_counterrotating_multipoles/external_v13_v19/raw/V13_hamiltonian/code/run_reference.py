import json,subprocess,time,sys
from pathlib import Path
D=Path(__file__).resolve().parents[1]/'data'; N=int(sys.argv[1]); steps=int(sys.argv[2]); off=int(sys.argv[3]); eps=float(sys.argv[4]); raw=(D/'jobs_focus.txt').read_text().splitlines(); jobs=[]
for l in raw:
 a=l.split();i=int(a[0]);
 if i in (3,5,131):a[-2]=str(eps*float(a[-2]));a[-1]=str(eps*float(a[-1]));jobs.append(' '.join(a))
tag=f'N{N}_o{off}_s{steps}_e{eps:g}';job=D/f'refjobs_{tag}.txt';job.write_text('\n'.join(jobs)+'\n');starts=D/f'refstarts_{tag}.txt';starts.write_text('\n'.join((D/'starts_focus.txt').read_text().splitlines()[off:off+N])+'\n');dest=D/f'ref_{tag}';dest.mkdir(exist_ok=True);t=time.monotonic();r=subprocess.run(['/tmp/v13_rf',str(steps),'1000',str(starts),str(job),str(dest)],capture_output=True,text=True,check=True);print(tag,time.monotonic()-t,r.stdout);open(D/'runtime_ref.txt','a').write(f'{tag} {time.monotonic()-t:.4f} s\n{r.stdout}')
