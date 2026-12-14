from pathlib import Path
import numpy as np,json
from scipy.linalg import expm
D=Path(__file__).resolve().parents[1]/'data'; C=D.parent/'code'
def poly(file):return {tuple(map(int,l.split()[:4])):complex(*map(float,l.split()[4:])) for l in file.read_text().splitlines()[1:]}
def diff(p,j):return {tuple(m[k]-(k==j) for k in range(4)):v*m[j] for m,v in p.items() if m[j]}
def horner(p,j=0):
 p={m:v for m,v in p.items() if v!=0}
 if not p:return '0.0'
 if j==4:return format(sum(p.values()),'.17g')
 by={}
 for m,v in p.items():by.setdefault(m[j],{})[m]=v
 k=max(by);s=horner(by[k],j+1)
 for i in range(k-1,-1,-1):
  a=horner(by.get(i,{}),j+1);s=f'({s}*x[{j}]'+('' if a=='0.0' else f'+({a})')+')'
 return s
for info in json.loads((D/'polynomial_audit.json').read_text()):
 id=info['id'];a=np.loadtxt(D/f'{id}_A.txt');o=['#pragma once','using Vec=std::array<double,4>;','static constexpr double g='+str(info['g'])+';', 'static constexpr double sigma='+str(info['sigma'])+';']
 for name in ['H2','Q','S2']:
  p=poly(D/f'{id}_{name}.txt');
  if name=='H2':
   o+=['inline Vec gradH(const Vec &x){return {'+','.join(horner({m:v.real for m,v in diff(p,j).items()}) for j in range(4))+'};}'];continue
  o+=[f'inline Vec grad{name}(const Vec &x,double c,double s){{return {{'+','.join(f'c*({horner({m:v.real for m,v in diff(p,j).items()})})-s*({horner({m:v.imag for m,v in diff(p,j).items()})})' for j in range(4))+'};}']
 o+=['static constexpr double A[4][4]={'+','.join('{'+','.join(map(str,row))+'}' for row in a)+'};']
 (C/f'poly_{id}.hpp').write_text('\n'.join(o))
 for steps in [4,8,16,32,64]:
  h=2*np.pi/steps; np.savetxt(D/f'{id}_E_{steps}.txt',expm(a*h/2))
