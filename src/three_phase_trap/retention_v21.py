"""V21 adapter: V20 physical model, checkpoints and Hermite first exits."""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import tomllib
import numpy as np
from . import retention_v20 as old

ROOT = old.ROOT
D = ROOT / 'outputs/mass_dependent_retention_v21'
CFG = ROOT / 'configs/retention_v21.toml'
P = tomllib.loads(CFG.read_text())
GRID = json.loads((old.OUT/'grid.json').read_text())
MS = np.unique(np.r_[old.MASSES, GRID['zoom']])
KEYS = P['keys']
LAM = dict(zip(['R4','L25','L50','L75','R8'], P['lambda_values'], strict=True))
TRIO = ['R4','R8','R44']
BETA = 2*old.H['sine'][8][0]/old.H['sine'][4][0]
X = old.starts(P['n']+P['additional_n'])
PHI = np.random.default_rng(P['seed']).uniform(0,2*np.pi,len(X))
MAN = old.OUT/'SHA256.json'
SIGN = b''.join(f.read_bytes() for f in [CFG, MAN, Path(__file__), Path(old.__file__)])

def verify_old():
    hashes = json.loads(MAN.read_text())
    for f,h in hashes.items():
        if hashlib.sha256((ROOT/f).read_bytes()).hexdigest()!=h:
            raise ValueError(f)
    return hashlib.sha256(MAN.read_bytes()).hexdigest()

def scale(name,case):
    b = BETA*LAM.get(name,0.)
    return {'peak':1/(1+b),'rms':1/np.hypot(1,b)}.get(case,1.)

def field(name,m,case='base',phase=0.):
    mod = old.model(name if name in TRIO else 'R8',m)
    c,s = mod.cosine.copy(),mod.sine.copy()
    if name in LAM and len(c)>8:
        c[8] *= LAM[name]
        s[8] *= LAM[name]
    # Rotate both quadratures because V20.rf evaluates at zero phase.
    a,b = np.cos(phase),np.sin(phase)
    return replace(mod, cosine=a*c+b*s, sine=a*s-b*c,
                   coupling=mod.coupling*scale(name,case),name=name)

def phase_of(case,i):
    if case=='random':
        return PHI[i]
    if case.startswith('p'):
        return 0. if case=='peak' else 2*np.pi*int(case[1:])/P['phase_count']
    return 0.

def initial(case,m):
    x = X.copy()
    if case=='energy':
        x[:,1] *= np.sqrt(P['energy_reference']/m)
    return x

def alias(case,name,m):
    if case=='p0' or (case=='energy' and m==P['energy_reference']) or (
            case in ['rms','peak'] and name=='R4'):
        return 'base'
    return case

def get(case,name,m,n,step=None,repeat=False):
    case = alias(case,name,m)
    h = step or P['steps']
    x = initial(case,m)
    rows = []
    for i in range(0,n,P['block']):
        xi = x[i:min(n,i+P['block'])]
        tag = f'{name}_{m:.6f}_{h}_{i}_{len(xi)}.npz'
        src = old.OUT/'raw'/('A_'+tag)
        def run():
            if case=='random':
                return np.vstack([old.rf(field(name,m,case,PHI[i+j]),xi[j:j+1],h,max(P['horizons']))
                                  for j in range(len(xi))])
            return old.rf(field(name,m,case,phase_of(case,i)),xi,h,max(P['horizons']))
        if case=='base' and name in TRIO and src.exists():
            with np.load(src) as data:
                arr = data['result']
        else:
            path = D/'raw'/(case+'_'+tag)
            arr = old.checkpoint(path,SIGN+path.name.encode()+xi.tobytes(),run)
        if repeat and i==0:
            np.testing.assert_array_equal(arr,run())
        rows.append(arr)
    return np.vstack(rows)

def jobs():
    for name in LAM:
        for m in MS:
            yield 'base',name,m,P['n']+(P['additional_n'] if m in KEYS else 0)
    for m in KEYS:
        yield 'base','R44',m,P['n']+P['additional_n']
        for name in LAM:
            for case in ['peak','rms']:
                yield case,name,m,P['n']
        for name in TRIO:
            yield 'energy',name,m,P['n']
            for j in range(P['phase_count']):
                yield 'p'+str(j),name,m,P['phase_n']
            yield 'random',name,m,P['random_n']

def checks():
    for m in KEYS:
        for name in [*LAM,'R44']:
            yield 'base',name,m
        for case in ['energy','random']:
            for name in TRIO:
                yield case,name,m
