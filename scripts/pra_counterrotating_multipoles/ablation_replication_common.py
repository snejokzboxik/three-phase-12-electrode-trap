"""Frozen inputs and physical identity for V5 stage F; no new launches here."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import run_pilot as c
from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel

ROOT,BASE=c.ROOT,c.BASE
OUT=BASE/'ablation_replication'
OLD=ROOT/'outputs/long_time_confinement/v1/ablation_h50_cap16_N1000'
VARIANTS=('n4','n4n8','full','no8')


def frozen(path,data):
    data=c.encode(data) if not isinstance(data,bytes) else data
    if path.exists():
        if path.read_bytes()!=data:raise RuntimeError(f'Frozen F input changed: {path}')
    else:
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)


def model(scheme,variant,mesh=50):
    if scheme not in ('R','S') or variant not in VARIANTS or mesh not in (50,35):raise ValueError('Unknown ablation field')
    fields=c.read_json(BASE/'fields/legacy_fields.json');key=f'P4_h{mesh}_{scheme}_{variant}';field=fields[key]
    if c.sha(ROOT/field['source'])!=field['source_sha256']:raise RuntimeError('FEM coefficient source changed')
    cosine=np.array(field['cosine_real'])+1j*np.array(field['cosine_imag'])
    sine=np.array(field['sine_real'])+1j*np.array(field['sine_imag'])
    if hashlib.sha256(np.r_[cosine,sine].tobytes()).hexdigest()!=field['packed_complex_sha256']:
        raise RuntimeError('Full complex field payload differs')
    # Keep the actual original coupling and voltage for every variant and mesh.
    old=c.read_json(OLD/'config.json')['models'][scheme]
    return DimensionlessRFModel(cosine,sine,old['coupling'],phase_rad=0.,name=key),field,old['voltage_V']


def lab_starts():
    rows=c.read_csv(BASE/'starts/ablation_lab.csv')
    if len(rows)!=4096 or {int(r['id']) for r in rows}!=set(range(4096)):
        raise RuntimeError('Ablation ID population differs')
    seeds=c.read_csv(BASE/'seeds.csv')
    if len({int(r['seed']) for r in seeds})!=len(seeds):raise RuntimeError('Global seed collision')
    for r in rows:
        rep=int(r['replicate']);identifier=int(r['id'])
        if rep!=identifier//256 or int(r['sample_index'])!=identifier%256:raise RuntimeError('ID/scramble identity differs')
        kind='legacy' if rep<4 else 'ablation_new'
        seed=next(int(s['seed']) for s in seeds if s['seed_set']==kind and int(s['replicate'])==rep)
        if seed!=int(r['seed']):raise RuntimeError('Start seed differs')
    old=np.loadtxt(ROOT/'outputs/long_time_confinement/v1/source_archive/starts_p8.csv',delimiter=',',skiprows=1)
    material=np.array([[float(r[k]) for k in ('x_R','y_R','vx_Romega','vy_Romega')] for r in rows])
    if not np.array_equal(material[:1024],old[:1024]):raise RuntimeError('Actual legacy lab states differ')
    # Replicas 4..7 here are NEW seeds; identical integer IDs in the old
    # 2048-start archive never authorize reuse of those old trajectories.
    if np.array_equal(material[1024:2048],old[1024:2048]):raise RuntimeError('New starts accidentally alias old tail')
    return rows,old


def source_hashes():
    paths=[Path(__file__),ROOT/'scripts/pra_counterrotating_multipoles/run_pilot.py',
           ROOT/'src/three_phase_trap/compiled_acceptance.py',ROOT/'src/three_phase_trap/native/dop853_n48.cpp',
           ROOT/'outputs/article_control_study/v6/build/dop853_n48.dll']
    return {p.relative_to(ROOT).as_posix():c.sha(p) for p in paths}
