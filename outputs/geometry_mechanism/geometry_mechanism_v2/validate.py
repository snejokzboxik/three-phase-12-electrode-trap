import numpy as np,pandas as pd,json,hashlib,zipfile,sys,platform
from scipy.optimize import minimize_scalar
from barriers import psi,scale
from average import deriv,acc
rng=np.random.default_rng(20261201);z=.98*np.sqrt(rng.random(1024))*np.exp(2j*np.pi*rng.random(1024));h=1e-5;co=np.load('coeff.npy');cs=pd.read_csv('cases.csv');rows=[]
for i in [28,29,30,31,32,33,34,35]:
 c=co[i];f=np.array([acc(x,c[0],c[1:12],c[12:23]) for x in z]);fd=-(psi(z+h,c)-psi(z-h,c))/(2*h)-1j*(psi(z+1j*h,c)-psi(z-1j*h,c))/(2*h);err=np.max(abs(f-fd))/np.max(abs(f));rows.append([i,err]);assert err<1e-6
pd.DataFrame(rows,columns=['case','gradient_rel_max']).to_csv('gradient_validation.csv',index=False)
# independent full radial envelope. This is separate from grid-based minimax. angular minimum at each radius.
r=np.linspace(0,1,2001); ang=np.linspace(0,np.pi/2,721);zz=r[:,None]*np.exp(1j*ang[None,:]);rows=[]
for i in cs[cs.label.str.match(r'(g|ext_g)\d') & (cs.scheme=='S')].case:
 v=psi(zz,co[i]);env=v.min(axis=1);j=np.argmax(env);lower=env[j]*scale;theta=ang[np.argmin(v[j])];ray=psi(r*np.exp(1j*theta),co[i]);upper=ray.max()*scale;rows.append([i,r[j]*8,theta,lower,upper]);
pd.DataFrame(rows,columns='case full_radial_envelope_max_radius_mm minimizing_angle_rad radial_envelope_lower_eV fixed_ray_upper_eV'.split()).merge(cs,on='case').to_csv('radial_envelope_check.csv',index=False)
# Audit original ZIP and baseline field difference.
import os
p=os.environ.get('RETENTION_ARCHIVE','/mnt/data/12_electrode_retention_2048.zip')
with zipfile.ZipFile(p) as zf:
 assert zf.testzip() is None
 entries=zf.read('SHA256SUMS.txt').decode().splitlines(); good=0
 for entry in entries:
  hash,name=entry.split(maxsplit=1);name=name.strip().lstrip('*');assert hashlib.sha256(zf.read(name)).hexdigest()==hash;good+=1
 f=np.load('fields.npy')[9,0];base=co[32,1:12];diff4=abs(f[4].real-base[0])/abs(base[0]);diff8=abs(f[8].real-base[1])/abs(base[1]);
 report=dict(archive_sha256=hashlib.sha256(open(p,'rb').read()).hexdigest(),verified_archive_entries=good,baseline_c4_rel=diff4,baseline_c8_rel=diff8,gradient_max=max(v[1] for v in rows) if False else float(pd.read_csv('gradient_validation.csv').gradient_rel_max.max()),python=sys.version,platform=platform.platform(),note='MFS boundary solve, no P4 FEM newly computed; symmetry-projected P4 baseline coefficients; fixed-step Yoshida RF event sampled at step endpoints')
 open('validation.json','w').write(json.dumps(report,indent=2));print(report)
