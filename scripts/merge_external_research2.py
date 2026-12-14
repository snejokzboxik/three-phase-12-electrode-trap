"""Import the expanded V6--V19 package and audit outcomes without executing it.

Original names resolve through IMPORT_MANIFEST.json. Identical bytes, including
previously imported V6--V10, are stored once. No original campaign is rewritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path, PurePosixPath
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/pra_counterrotating_multipoles/external_v13_v19'
sys.path.insert(0, str(ROOT / 'src'))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def safe_relative(name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:
        raise ValueError(f'Unsafe source name: {name}')
    return p.as_posix()


def write(name, value):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    if name.endswith('.json'):
        p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    else:
        with p.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(value[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(value)


class Imported:
    def __init__(self):
        self.index = json.loads((OUT / 'IMPORT_MANIFEST.json').read_text(encoding='utf-8'))

    def path(self, name):
        p = (ROOT / safe_relative(self.index['files'][name]['stored_path'])).resolve()
        if not p.is_relative_to(ROOT):
            raise ValueError('Stored path escapes repository')
        return p

    def read(self, name):
        return self.path(name).read_bytes()

    def js(self, name):
        return json.loads(self.read(name))

    def rows(self, name):
        return list(csv.DictReader(io.StringIO(self.read(name).decode('utf-8-sig'))))

    def array(self, name):
        import numpy as np
        return np.loadtxt(io.BytesIO(self.read(name)))


def import_source(source):
    source = source.resolve()
    sums, seen = {}, set()
    for line in (source / 'SHA256SUMS_ALL.txt').read_text(encoding='utf-8-sig').splitlines():
        digest, name = line.split(maxsplit=1)
        name = safe_relative(name.lstrip('*'))
        if name.casefold() in seen:
            raise ValueError('Duplicate source checksum')
        seen.add(name.casefold())
        sums[name] = digest
    actual = {p.relative_to(source).as_posix() for p in source.rglob('*') if p.is_file()}
    if actual != set(sums) | {'SHA256SUMS_ALL.txt'}:
        raise ValueError('Outer checksum inventory is incomplete')
    data = {}
    for name in sorted(actual):
        p = source / name
        if p.is_symlink() or not p.resolve().is_relative_to(source):
            raise ValueError('Source symlink refused')
        payload = p.read_bytes()
        if name in sums and sha(payload) != sums[name]:
            raise ValueError('Checksum mismatch: ' + name)
        data[name] = payload
    origin = json.loads(data['00_SOURCE_MANIFEST.json'])
    for name, row in origin['files'].items():
        safe_relative(name)
        if name not in data or sha(data[name]) != row['sha256'] or len(data[name]) != row['bytes']:
            raise ValueError('Original source metadata differs: ' + name)
    previous = ROOT / 'outputs/pra_counterrotating_multipoles/external_v6_v10'
    by_hash = {}
    for p in sorted((previous / 'raw').rglob('*')):
        if p.is_file():
            by_hash.setdefault(sha(p.read_bytes()), p)
    records, new_files, previous_files = {}, 0, 0
    # Prefer actual results to redundant provenance copies as the canonical path.
    for name in sorted(data, key=lambda n: ('/provenance/' in n, n)):
        payload = data[name]
        digest = sha(payload)
        p = by_hash.get(digest)
        if p is not None and p.is_relative_to(previous):
            previous_files += 1
        if p is None:
            p = OUT / 'raw' / name
            if p.exists() and p.read_bytes() != payload:
                raise ValueError('Existing imported content differs: ' + name)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(payload)
            by_hash[digest] = p
            new_files += 1
        records[name] = dict(sha256=digest, bytes=len(payload), stored_path=p.relative_to(ROOT).as_posix(),
                             source_archive=origin['files'].get(name, {}).get('source', 'expanded package metadata'))
    index = dict(schema=1, integration_date='2026-12-06', source_directory=str(source),
                 source_checksum_sha256=sha(data['SHA256SUMS_ALL.txt']),
                 source_manifest_entries=len(origin['files']), source_files=len(records),
                 new_unique_files=new_files, references_to_previous_import=previous_files,
                 scope='V6--V19 source bytes; V16 has a task specification only; imported code not executed',
                 files=dict(sorted(records.items())))
    old = OUT / 'IMPORT_MANIFEST.json'
    if old.exists() and json.loads(old.read_text(encoding='utf-8')) != index:
        raise ValueError('Frozen import index would change')
    write('IMPORT_MANIFEST.json', index)


def verify():
    p = Imported()
    checked = {}
    for name, row in p.index['files'].items():
        path = p.path(name)
        if path not in checked:
            b = path.read_bytes()
            checked[path] = sha(b), len(b)
        if checked[path] != (row['sha256'], row['bytes']):
            raise ValueError('Imported bytes changed: ' + name)
    result = dict(status='PASS', source_files=len(p.index['files']), stored_unique_files=len(checked),
                  references_to_previous_import=p.index['references_to_previous_import'],
                  source_manifest_entries=p.index['source_manifest_entries'],
                  RF_integrations_by_integrity_check=0, FEM_solves_by_integrity_check=0)
    write('analysis/integrity.json', result)
    print(json.dumps(result), flush=True)
    return p


def audit_v18(p):
    import numpy as np
    from three_phase_trap.external_spectral import radial_predictions
    from three_phase_trap.refined_averaging import refined_radial_predictions
    base = 'V18_research/'
    groups = defaultdict(list)
    for r in p.rows(base + 'data/individual.csv'):
        groups[r['dataset'], int(r['field'])].append(r)
    stored = {(r['dataset'], int(r['id']), r['model']): r for r in p.rows(base + 'data/per_field.csv')}
    setups = {
        'calibration': ('provenance', 'v10_protocol.json', 'v10_starts.txt', 'v10_rf128', 1000),
        'same_field_holdout': ('provenance', 'v10_protocol.json', 'v10_holdout.txt', 'v10_holdout128', 1000),
        'new_fields_1000': ('data', 'new_protocol.json', 'new_starts.txt', 'new256', 1000),
        'new_fields_5000': ('data', 'new_protocol.json', 'new_starts.txt', 'new256', 5000),
        'v17_radial_5000': ('provenance', 'v17_radial_protocol.json', 'v17_starts.txt', 'v17_rf256', 5000),
    }
    rec = []
    for ds, (folder, protocol, startfile, rf, horizon) in setups.items():
        root = base + folder + '/'
        starts = p.array(root + startfile)
        for cfg in p.js(root + protocol)['rows']:
            i = cfg['id']
            if ds in ('calibration', 'same_field_holdout') and i >= 80:
                continue
            rows = groups.pop((ds, i))
            n = len(starts)
            if len(rows) != n or [int(r['start']) for r in rows] != list(range(n)):
                raise ValueError('V18 case/start inventory differs')
            y = rf_labels(p.rows(root + rf + f'/{i}.csv'), n, horizon)
            np.testing.assert_array_equal(y, [int(r['RF']) for r in rows])
            preds = {'V10': radial_predictions(cfg['terms'], cfg['g'], cfg['eta'], starts)[2],
                     'best': refined_radial_predictions(cfg['terms'], cfg['g'], cfg['eta'], starts, cfg['phase'])}
            for model, x in preds.items():
                np.testing.assert_array_equal(x, [int(r[model]) for r in rows])
                a = scores(x, y)
                for col, target in [('rf', 'RF'), ('pred', 'pred'), ('error', 'error'), ('acc', 'accuracy'),
                                    ('false_protected', 'false_protected'), ('false_unprotected', 'false_unprotected')]:
                    if abs(float(stored[ds, i, model][col]) - a[target]) > 1e-10:
                        raise ValueError('V18 summary differs')
                rec.append(dict(dataset=ds, field=i, T=horizon, n=n, model=model, **a))
    if groups:
        raise ValueError('Unmatched V18 individuals')
    metrics = []
    for ds in setups:
        for model in ('V10', 'best'):
            a = [r for r in rec if r['dataset'] == ds and r['model'] == model]
            metrics.append(dict(dataset=ds, model=model, fields=len(a), case_start_observations=sum(r['n'] for r in a),
                                MAE_pp=float(np.mean([abs(r['error']) for r in a])),
                                max_error_pp=max(abs(r['error']) for r in a),
                                accuracy=float(np.mean([r['accuracy'] for r in a]))))
    for r in p.rows(base + 'data/metrics.csv'):
        if r['model'] not in ('V10', 'best'):
            continue
        m = next(x for x in metrics if (x['dataset'], x['model']) == (r['dataset'], r['model']))
        if abs(m['MAE_pp'] - float(r['MAE'])) > 1e-10:
            raise ValueError('V18 aggregate differs')
    write('analysis/V18_per_field_recomputed.csv', rec)
    write('analysis/V18_metrics_recomputed.csv', metrics)
    write('analysis/V18_audit.json', dict(status='PASS', compared_models=['V10', 'best'],
          independently_recomputed_case_start_observations=sum(r['n'] for r in rec) // 2,
          label_disagreements=0, limitation='1000 and 5000 observations reuse the same 12-field trajectories'))


def audit_long_time(p):
    base = 'V17_research/data/'
    rec, late = [], []
    for row in p.rows(base + 'survival_summary.csv'):
        i, n, steps, horizon, t = [int(row[k]) for k in ('field', 'n', 'steps', 'horizon', 'T')]
        folder = ('rf100k' if horizon == 100000 else 'rf') + str(steps)
        y = rf_labels(p.rows(base + folder + f'/{i}.csv'), n, t)
        if int(y.sum()) != int(row['survived']) or abs(float(y.mean()) - float(row['S'])) > 1e-12:
            raise ValueError('Long-time survival summary differs')
        rec.append(dict(field=i, n=n, steps=steps, horizon=horizon, T=t, retained=int(y.sum()), retention_pct=100 * float(y.mean())))
        if n == 64 and steps == 256 and t == 100000:
            raw = p.rows(base + folder + f'/{i}.csv')
            early = rf_labels(raw, n, 1000)
            middle = rf_labels(raw, n, 10000)
            late.append(dict(field=i, starts=64, retained_1000=int(early.sum()), retained_10000=int(middle.sum()),
                             retained_100000=int(y.sum()), losses_1000_to_100000=int(early.sum() - y.sum())))
    write('analysis/V17_survival_recomputed.csv', rec)
    write('analysis/V17_late_losses_same_64.csv', late)


def bridge_v5():
    """Apply frozen V19 coefficients to our existing physical centre starts."""
    import numpy as np
    from three_phase_trap.refined_averaging import refined_radial_predictions
    v5 = ROOT / 'outputs/pra_counterrotating_multipoles/v5/synthetic'
    source = v5 / 'analysis/individual_outcomes.csv'
    manifest = json.loads((v5 / 'MANIFEST_SHA256_stage_D.json').read_text(encoding='utf-8'))
    if sha(source.read_bytes()) != manifest[source.relative_to(ROOT).as_posix()]['sha256']:
        raise ValueError('Frozen V5 outcomes changed')
    groups, metadata, excluded = defaultdict(list), {}, 0
    with source.open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            if r['launch_protocol'] != 'fixed_centre':
                excluded += 1
                continue
            if r['status_rf'] not in ('retained', 'escaped', 'initial_exit'):
                raise ValueError('V5 has unresolved RF statuses')
            groups[r['case_id']].append(r)
            metadata[r['case_id']] = r
    oldfile = ROOT / 'outputs/pra_counterrotating_multipoles/external_v6_v10/analysis/V5_transfer_replicates.csv'
    with oldfile.open(encoding='utf-8', newline='') as f:
        old = {r['case_id']: r for r in csv.DictReader(f)}
    rec, individuals = [], []
    for key, rows in groups.items():
        r = metadata[key]
        g, eta, beta, phase, scale = [float(r[k]) for k in ('g', 'eta', 'beta', 'phase_rad', 'g_scale')]
        p = int(r['p'])
        n = int(r['n']) if r['n'] else p + 1
        if beta == 0:
            n = p + 1
        terms = [[p, 0., g, 0., 0.], [n, 0., 0., 0., -g * beta]]
        states = np.array([[float(a[k]) for k in ('centre_x', 'centre_y', 'centre_vx_tau', 'centre_vy_tau')] for a in rows])
        starts = states.copy()
        starts[:, 2:] /= g * math.sqrt(eta)
        pred = refined_radial_predictions(terms, g, eta, starts, phase)
        y = np.array([a['status_rf'] == 'retained' for a in rows])
        regime = 'phase_control' if phase != 0 else 'main_g0p5_g1' if scale <= 1 else 'strong_g' + str(scale)
        record = dict(case_id=key, p=p, n=r['n'], beta=beta, g=g, g_scale=scale, eta=eta, phase_rad=phase,
                      regime=regime, n_starts=len(rows), V10_pct=float(old[key]['frozen_chi_pct']), **scores(pred, y))
        rec.append(record)
        individuals.extend(dict(case_id=key, id=int(a['id']), RF=int(y[j]), V19=int(pred[j])) for j, a in enumerate(rows))
    conditions = defaultdict(list)
    for r in rec:
        conditions[tuple(r[k] for k in ('p', 'n', 'beta', 'g', 'g_scale', 'eta', 'phase_rad', 'regime'))].append(r)
    cases = []
    for rr in conditions.values():
        r = {k: rr[0][k] for k in ('p', 'n', 'beta', 'g', 'g_scale', 'eta', 'phase_rad', 'regime')}
        r.update(replicates=len(rr), n_starts=sum(a['n_starts'] for a in rr))
        for k in ('RF', 'pred', 'V10_pct', 'accuracy', 'false_protected', 'false_unprotected'):
            r[k] = float(np.average([a[k] for a in rr], weights=[a['n_starts'] for a in rr]))
        r.update(V19_error_pp=r['pred'] - r['RF'], V10_error_pp=r['V10_pct'] - r['RF'])
        cases.append(r)
    metrics = []
    for group in ('all', *sorted({r['regime'] for r in cases})):
        rr = cases if group == 'all' else [r for r in cases if r['regime'] == group]
        metrics.append(dict(group=group, conditions=len(rr), case_start_pairs=sum(r['n_starts'] for r in rr),
                            V10_MAE_pp=float(np.mean([abs(r['V10_error_pp']) for r in rr])),
                            V19_MAE_pp=float(np.mean([abs(r['V19_error_pp']) for r in rr])),
                            V19_max_error_pp=max(abs(r['V19_error_pp']) for r in rr),
                            V19_accuracy=float(np.mean([r['accuracy'] for r in rr]))))
    write('analysis/V5_transfer_replicates.csv', rec)
    write('analysis/V5_transfer_cases.csv', cases)
    write('analysis/V5_transfer_individual.csv', individuals)
    write('analysis/V5_transfer_metrics.csv', metrics)
    write('analysis/V5_transfer_audit.json', dict(status='PASS_RETROSPECTIVE_TRANSFER', source_sha256=sha(source.read_bytes()),
          implementation_sha256=sha((ROOT / 'src/three_phase_trap/refined_averaging.py').read_bytes()),
          conditions=len(cases), case_start_pairs=len(individuals), excluded_fixed_lab=excluded,
          theta=.27, lam=.5, refit=False, new_RF=0,
          limitation='Retrospective transfer on shared starts, no new holdout; a negative model label is not an RF loss'))
    print(json.dumps(metrics), flush=True)


def rf_diagnostic(p, refine=False):
    """One purposively selected state per new field; no tuning or population CI."""
    from concurrent.futures import ThreadPoolExecutor
    import time
    import numpy as np
    from three_phase_trap.external_spectral import rf_model, centre_launch
    from three_phase_trap.counterrotating import centre_to_lab
    from three_phase_trap.compiled_acceptance import library, compiled_segment
    base = 'V19_research/'
    groups = defaultdict(list)
    for r in p.rows(base + 'data/dynamic_individual.csv'):
        if r['dataset'] in ('new_mixed', 'new_leading'):
            groups[r['dataset'], int(r['field'])].append(r)
    configs = {ds: {r['id']: r for r in p.js(base + 'data/' + name)['rows']}
               for ds, name in [('new_mixed', 'new_protocol.json'), ('new_leading', 'leading_protocol.json')]}
    starts = p.array(base + 'data/new_starts.txt')
    tasks = []
    for (ds, i), rows in sorted(groups.items()):
        fp = [r for r in rows if r['V19'] == '1' and r['RF'] == '0']
        fn = [r for r in rows if r['V19'] == '0' and r['RF'] == '1']
        retained = [r for r in rows if r['RF'] == '1']
        r = (fp or fn or retained or rows)[0]
        tasks.append(dict(dataset=ds, field=i, start=int(r['start']), archive_RF=int(r['RF']),
                          archive_V19=int(r['V19']), reason='first false positive, else false negative, else retained, else first start'))
    if refine:
        prior = list(csv.DictReader((OUT / 'analysis/independent_RF_outcomes.csv').open(encoding='utf-8')))
        selected = set()
        for j in range(0, len(prior), 2):
            a, b = prior[j:j+2]
            if a['status'] != b['status'] or (b['status'] == 'retained') != bool(int(b['archive_RF'])):
                selected.add((b['dataset'], int(b['field']), int(b['start'])))
        tasks = [t for t in tasks if (t['dataset'], t['field'], t['start']) in selected]
    prefix = 'independent_RF_refinement' if refine else 'independent_RF'
    design = dict(selection=tasks, horizon_RF=5000, caps=[128, 256] if refine else [16, 64],
                  rtol=2e-12 if refine else 2e-10, atol=2e-14 if refine else 2e-12,
                  source_sha256=sha(p.read(base + 'data/dynamic_individual.csv')),
                  scope='Purposefully difficult diagnostic, not new independent starts or accuracy estimate',
                  backend_sha256=sha((ROOT / 'outputs/article_control_study/v6/build/dop853_n48.dll').read_bytes()))
    write(f'analysis/{prefix}_design.json', design)
    library()
    def run(task, cap):
        cfg = configs[task['dataset']][task['field']]
        model = rf_model(cfg['terms'], cfg['phase'])
        centre = centre_launch(cfg['terms'], cfg['g'], cfg['eta'], starts[task['start']])
        lab, _ = centre_to_lab(model, centre, 0., require_regular=False)
        if np.linalg.norm(lab[:2]) >= 1:
            status, reached = 'initial_exit', 0.
        else:
            result, _ = compiled_segment(model, lab, 0., 5000., rtol=design['rtol'], atol=design['atol'],
                                         max_step_rf=1 / cap, samples_per_rf=1)
            status, reached = result.status, result.reached_period
        return dict(**task, cap=cap, status=status, reached_RF=reached)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(run, task, cap) for task in tasks for cap in design['caps']]
        outcomes = [job.result() for job in jobs]
    write(f'analysis/{prefix}_outcomes.csv', outcomes)
    audit = dict(status='COMPLETED_DIAGNOSTIC', states=len(tasks), integrations=len(outcomes),
                 seconds=time.monotonic() - started,
                 numeric_errors=sum(r['status'] == 'numerical_error' for r in outcomes),
                 cap_status_changes=sum(outcomes[j]['status'] != outcomes[j+1]['status'] for j in range(0, len(outcomes), 2)),
                 archive_disagreements_by_cap={str(cap): sum((r['status'] == 'retained') != bool(r['archive_RF'])
                                                for r in outcomes if r['cap'] == cap) for cap in design['caps']},
                 limitation='Small nonrandom sample from existing starts. This cannot validate every RF fate or estimate population accuracy.')
    write(f'analysis/{prefix}_audit.json', audit)
    print(json.dumps(audit), flush=True)


def labels(rows, column, n):
    ids = [int(r['id']) for r in rows]
    if ids != list(range(n)):
        raise ValueError('Missing, duplicate or reordered start IDs')
    return [int(r[column]) for r in rows]


def rf_labels(rows, n, horizon):
    import numpy as np
    status = np.array(labels(rows, 'status', n))
    times = np.array([float(r['exit_rf']) for r in rows])
    if not np.isin(status, [0, 1, 2]).all() or not np.isfinite(times).all() or (times < 0).any():
        raise ValueError('Unresolved/invalid RF outcome')
    if (times[status == 2] != 0).any() or (times[status == 1] < horizon).any():
        raise ValueError('Invalid initial-exit or retained horizon')
    # A finite-time observation of a longer run: exit exactly at T is a loss.
    return (status == 1) | (times > horizon)


def scores(pred, ref):
    import numpy as np
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    return dict(RF=100 * ref.mean(), pred=100 * pred.mean(), error=100 * (pred.mean() - ref.mean()),
                accuracy=100 * (pred == ref).mean(), false_protected=100 * (pred & ~ref).mean(),
                false_unprotected=100 * (~pred & ref).mean())


def audit(p):
    import numpy as np
    from three_phase_trap.external_spectral import radial, radial_predictions
    from three_phase_trap.refined_averaging import refined_radial_predictions
    base = 'V19_research/'
    setups = {
        'v10': ('provenance/v10', 'protocol.json', 'starts.txt', 'rf128', 'rf64', 1000),
        'v10_holdout': ('provenance/v10', 'protocol.json', 'starts_holdout.txt', 'holdout128', None, 1000),
        'mixed_external': ('provenance/mixed_external', 'protocol.json', 'starts.txt', 'rf128', 'rf64', 1000),
        'v17_long': ('provenance/v17', 'protocol.json', 'starts.txt', 'rf256', 'rf128', 5000),
        'new_mixed': ('data', 'new_protocol.json', 'new_starts.txt', 'new256', 'new128', 5000),
        'new_leading': ('data', 'leading_protocol.json', 'new_starts.txt', 'leading256', 'leading128', 5000),
    }
    grouped = defaultdict(list)
    for r in p.rows(base + 'data/dynamic_individual.csv'):
        grouped[r['dataset'], int(r['field'])].append(r)
    stored = {(r['dataset'], int(r['field']), r['model']): r for r in p.rows(base + 'data/dynamic_per_field.csv')}
    rec, registry, rad_checks, controls = [], [], [], []
    used = set()
    for ds, (folder, protocol, startsfile, rf, coarse, horizon) in setups.items():
        root = base + folder + '/'
        cfgs = p.js(root + protocol)['rows']
        starts = p.array(root + startsfile)
        for cfg in cfgs:
            i = cfg['id']
            key = ds, i
            if key not in grouped:
                raise ValueError('Protocol case absent from individuals')
            used.add(key)
            rows = grouped[key]
            n = len(starts)
            if len(rows) != n or [int(r['start']) for r in rows] != list(range(n)) or any(int(r['T']) != horizon for r in rows):
                raise ValueError('Invalid individual case/start/time keys')
            y = rf_labels(p.rows(root + rf + f'/{i}.csv'), n, horizon)
            np.testing.assert_array_equal(y, [int(r['RF']) for r in rows])
            israd = radial(cfg['terms'])
            predictions = {}
            for model in ('V10', 'V19'):
                x = np.array([int(r[model]) for r in rows])
                if not np.isin(x, [0, 1]).all():
                    raise ValueError('Nonbinary prediction')
                predictions[model] = x
                if not israd:
                    if model == 'V19':
                        name = base + f'data/slow/{ds}/m1_32/{i}.csv'
                    elif ds in ('v10', 'v10_holdout', 'mixed_external'):
                        slow = 'holdout_slow32' if ds == 'v10_holdout' else 'slow32'
                        name = root + f'{slow}/{i}.csv'
                    else:
                        name = base + f'data/slow/{ds}/m0_32/{i}.csv'
                    raw = p.rows(name)
                    col = 'slowfull' if 'slowfull' in raw[0] else 'retained'
                    np.testing.assert_array_equal(x, labels(raw, col, n))
                s = scores(x, y)
                old = stored[ds, i, model]
                for col, value in s.items():
                    if abs(float(old[col]) - value) > 1e-10:
                        raise ValueError(f'Summary mismatch: {ds}/{i}/{model}/{col}')
                rec.append(dict(dataset=ds, field=i, category=cfg['category'], branch='radial' if israd else 'slow_dynamics',
                                T=horizon, n=n, model=model, **s))
            if israd:
                old = radial_predictions(cfg['terms'], cfg['g'], cfg['eta'], starts)[2]
                new = refined_radial_predictions(cfg['terms'], cfg['g'], cfg['eta'], starts, cfg['phase'])
                olddiff = int(np.count_nonzero(old != predictions['V10']))
                newdiff = int(np.count_nonzero(new != predictions['V19']))
                if olddiff or newdiff:
                    raise ValueError(f'Independent radial implementation differs: {ds}/{i}: {olddiff}/{newdiff}')
                rad_checks.append(dict(dataset=ds, field=i, starts=n, V10_disagreements=olddiff, V19_disagreements=newdiff))
            control = dict(dataset=ds, field=i, RF_disagree_pp=None, RF_delta_pp=None)
            if coarse and root + coarse + f'/{i}.csv' in p.index['files']:
                yc = rf_labels(p.rows(root + coarse + f'/{i}.csv'), n, horizon)
                control.update(RF_disagree_pp=100 * np.mean(y != yc), RF_delta_pp=100 * abs(y.mean() - yc.mean()))
            if not israd:
                for tag in ('m1_16', 'm1_32grid201', 'm0_16'):
                    name = base + f'data/slow/{ds}/{tag}/{i}.csv'
                    if name in p.index['files']:
                        a = np.array(labels(p.rows(name), 'retained', n), bool)
                        ref = predictions['V10' if tag == 'm0_16' else 'V19']
                        control[tag + '_disagree_pp'] = 100 * np.mean(a != ref)
                        control[tag + '_delta_pp'] = 100 * abs(a.mean() - ref.mean())
            controls.append(control)
            registry.append(dict(dataset=ds, field=i, label=cfg['label'], T=horizon, n=n,
                                 starts_sha256=sha(p.read(root + startsfile)),
                                 spectrum_sha256=sha(json.dumps(cfg['terms'], separators=(',', ':')).encode()),
                                 protocol_path=p.path(root + protocol).relative_to(ROOT).as_posix(),
                                 role='calibration fields' if ds == 'v10' else 'same fields, different starts' if ds == 'v10_holdout' else 'staged new-field test' if ds.startswith('new_') else 'archived external test',
                                 FEM='symmetry-projected archive' if 'FEM' in cfg['category'] else 'no'))
    if used != set(grouped) or len(stored) != len(rec):
        raise ValueError('Extra or missing cases in summaries')
    metrics = []
    selections = {ds: {ds} for ds in setups}
    selections.update(historical_holdout={'v10_holdout', 'mixed_external'}, new_16={'new_mixed', 'new_leading'})
    for group, datasets in selections.items():
        for branch in ('all', 'radial', 'slow_dynamics', 'FEM'):
            for model in ('V10', 'V19'):
                a = [r for r in rec if r['dataset'] in datasets and r['model'] == model and
                     (branch == 'all' or r['branch'] == branch or branch == 'FEM' and 'FEM' in r['category'])]
                if not a:
                    continue
                metrics.append(dict(group=group, branch=branch, model=model, fields=len(a),
                                    case_start_pairs=sum(r['n'] for r in a),
                                    MAE_pp=float(np.mean([abs(r['error']) for r in a])),
                                    max_error_pp=max(abs(r['error']) for r in a),
                                    **{col: float(np.mean([r[col] for r in a])) for col in ('accuracy', 'error', 'false_protected', 'false_unprotected')}))
    for r in p.rows(base + 'data/dynamic_metrics.csv'):
        m = next(x for x in metrics if (x['group'], x['branch'], x['model']) == (r['dataset'], r['branch'], r['model']))
        for old, col in [('MAE', 'MAE_pp'), ('accuracy', 'accuracy'), ('bias', 'error'), ('false_protected', 'false_protected'), ('false_unprotected', 'false_unprotected')]:
            if abs(float(r[old]) - m[col]) > 1e-10:
                raise ValueError('Aggregate mismatch')
    write('analysis/V19_per_field_recomputed.csv', rec)
    write('analysis/V19_metrics_recomputed.csv', metrics)
    write('analysis/case_registry.csv', registry)
    write('analysis/independent_radial_checks.csv', rad_checks)
    # CSV control rows have varying columns.
    keys = list(dict.fromkeys(k for r in controls for k in r))
    write('analysis/numerical_controls.csv', [{k: r.get(k) for k in keys} for r in controls])
    result = dict(status='PASS_V19_DATA_AND_RADIAL_MODEL', case_start_pairs=sum(len(x) for x in grouped.values()),
                  cases=len(grouped), reference_RF_rows_checked=sum(len(x) for x in grouped.values()),
                  noncentral_predictions_checked_against_raw=True,
                  independently_recomputed_radial_labels=sum(r['starts'] for r in rad_checks),
                  radial_model_disagreements=0, frozen_theta=.27, frozen_lambda=.5,
                  calibration='80 historical central fields; holdout has new starts, not new fields',
                  limitations=['Noncentral model outputs audited from raw slow trajectories, not all reintegrated',
                               'V19 static metrics are ablations, dynamic metrics are the final comparison',
                               'Source RF128/256 are numerical comparisons, not exact oracles',
                               'V16 results absent; no new FEM solve; no claim of uniform individual accuracy'])
    write('analysis/data_audit.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path)
    parser.add_argument('--analyze', action='store_true')
    parser.add_argument('--bridge', action='store_true')
    parser.add_argument('--rf-diagnostic', action='store_true')
    parser.add_argument('--refine-rf', action='store_true')
    args = parser.parse_args()
    if args.source:
        import_source(args.source)
    package = verify()
    if args.analyze:
        audit(package)
        audit_v18(package)
        audit_long_time(package)
    if args.bridge:
        bridge_v5()
    if args.rf_diagnostic:
        rf_diagnostic(package)
    if args.refine_rf:
        rf_diagnostic(package, refine=True)
