"""Independent archive/data audit; never executes code from the supplied ZIPs.

Optional numerical checks use local RF code and independently written rotating
equations. Outputs are isolated from the frozen V5 and V6--V10 campaigns.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/pra_counterrotating_multipoles/external_v11_v12_review'
DEFAULT_SOURCE = Path('C:/Users/markf/Downloads/Telegram Desktop')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(name, value):
    path = OUT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if name.endswith('.json'):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    else:
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(value[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(value)


class Package:
    def __init__(self, path, prefix):
        self.path, self.prefix = path, prefix + '/'
        self.z = zipfile.ZipFile(path)
        members = self.z.infolist()
        names = [x.filename for x in members]
        assert len(names) == len(set(n.casefold() for n in names)), 'Duplicate ZIP member'
        assert all(not x.is_dir() for x in members)
        for item in members:
            p = PurePosixPath(item.filename)
            assert item.filename.startswith(self.prefix) and '..' not in p.parts
            assert not p.is_absolute() and '\\' not in item.filename and ':' not in item.filename
            assert (item.external_attr >> 16) & 0o170000 != 0o120000
        assert self.z.testzip() is None, 'CRC error'
        manifest = self.text('SHA256SUMS.txt')
        checked = set()
        for line in manifest.splitlines():
            digest, rel = line.split('  ', 1)
            assert rel not in checked and sha(self.read(rel)) == digest, rel
            checked.add(rel)
        assert checked == {n[len(self.prefix):] for n in names} - {'SHA256SUMS.txt'}
        self.integrity = dict(file=path.name, sha256=sha(path.read_bytes()),
                              files=len(names), inner_hashes=len(checked), CRC='PASS',
                              expanded_bytes=sum(x.file_size for x in members))
        for rel in ('README.md', 'REPORT_RU.md', 'THEORY_RU.md'):
            p = OUT / 'source_materials' / (prefix + '_' + rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            data = self.read(rel)
            if p.exists():
                assert p.read_bytes() == data, 'Previously copied source changed'
            else:
                p.write_bytes(data)

    def read(self, rel):
        return self.z.read(self.prefix + rel)

    def exists(self, rel):
        return self.prefix + rel in self.z.namelist()

    def text(self, rel):
        return self.read(rel).decode('utf-8-sig')

    def js(self, rel):
        return json.loads(self.text(rel))

    def rows(self, rel):
        return list(csv.DictReader(io.StringIO(self.text(rel))))

    def outcomes(self, rel, n):
        rows = self.rows(rel)
        assert len(rows) == n and [int(r['id']) for r in rows] == list(range(n)), rel
        result = []
        for row in rows:
            code, t = int(row['status']), float(row['exit_rf'])
            assert code in (0, 1, 2, 3) and math.isfinite(t) and 0 <= t <= 1000, rel
            assert code != 1 or t == 1000
            assert code != 2 or t == 0
            result.append(code)
        return result


def fraction(x):
    return 100 * sum(v == 1 for v in x) / len(x)


def compare(a, ref):
    n = len(a)
    assert n == len(ref)
    false_retained = sum(x == 1 and y != 1 for x, y in zip(a, ref))
    false_lost = sum(x != 1 and y == 1 for x, y in zip(a, ref))
    return dict(reference_pct=fraction(ref), prediction_pct=fraction(a),
                abs_error_pp=abs(fraction(a) - fraction(ref)),
                retained_agreement_pct=100 * (1 - (false_retained + false_lost) / n),
                status_agreement_pct=100 * sum(x == y for x, y in zip(a, ref)) / n,
                false_retained=false_retained, false_lost=false_lost,
                numeric_errors=a.count(3), points=n)


def aggregate(rows):
    return dict(cases=len(rows), points=sum(r['points'] for r in rows),
                MAE_pp=statistics.mean(r['abs_error_pp'] for r in rows),
                max_error_pp=max(r['abs_error_pp'] for r in rows),
                mean_retained_agreement_pct=statistics.mean(r['retained_agreement_pct'] for r in rows),
                numeric_errors=sum(r['numeric_errors'] for r in rows),
                exact_retention_cases=sum(r['abs_error_pp'] == 0 for r in rows),
                exact_individual_cases=sum(r['retained_agreement_pct'] == 100 for r in rows))


def v11_ref(p, cfg):
    i, group = cfg['id'], cfg['source']
    if group == 'history':
        return f'data/rf_history/{i}.csv'
    if group == 'mixed':
        return f'data/rf_mixed/{cfg["old_id"]}.csv'
    return f'data/rf128/{i}.csv' if p.exists(f'data/rf128/{i}.csv') else f'data/rf64/{i}.csv'


def audit(source):
    v11 = Package(source / 'V11_high_order_multipole_precision.zip', 'V11_precision')
    v12 = Package(source / 'V12_unified_rotating_frame_pilot.zip', 'V12_unified')
    write('archive_integrity.json', [v11.integrity, v12.integrity])
    configs = v11.js('data/protocol.json')['rows']
    cfgs = {r['id']: r for r in configs}
    assert len(configs) == len(cfgs) == 170
    # V11 moved the 24 mixed IDs to 212..235, preserving old_id=106..129.
    assert set(cfgs) == set(range(106)) | set(range(130, 170)) | set(range(212, 236))
    assert v11.read('data/protocol.json') == v12.read('data/v11_protocol.json')
    assert v11.read('code/scan.cpp') == v12.read('code/reference_scan.cpp')
    for kind in ('history', 'mixed', 'new', 'focus'):
        assert v11.read(f'data/starts_{kind}.txt') == v12.read(f'data/starts_{kind}.txt')
    assert v11.read('data/focus_protocol.json') == v12.read('data/focus_protocol.json')
    summaries = {int(r['id']): r for r in v11.rows('data/final_summary.csv')}
    stored = {int(r['id']): r for r in v12.rows('data/main_summary.csv')}
    focus_stored = {(int(r['id']), r['method'], int(r['steps'])): r
                    for r in v12.rows('data/focus_comparison.csv')}
    main, metrics, v11_rows, tasks = [], [], [], []
    inversions = Counter()
    for cfg in cfgs.values():
        i, group = cfg['id'], cfg['source']
        a = v12.outcomes(f'data/all_16_{group}/{i}.csv', 512)
        old = cfg['old_id'] if group == 'mixed' else i
        refpath = f'data/reference_{group}/{old}.csv'
        assert v12.read(refpath) == v11.read(v11_ref(v11, cfg)), refpath
        ref = v12.outcomes(refpath, 512)
        assert ref.count(3) == 0
        r = dict(id=i, group=group, label=cfg['label'], **compare(a, ref))
        for key, actual in [('rf_reference', r['reference_pct']), ('unified', r['prediction_pct']),
                            ('err', r['abs_error_pp']), ('agreement', r['retained_agreement_pct'])]:
            assert abs(float(stored[i][key]) - actual) < 1e-10, (i, key)
        assert abs(float(summaries[i]['rf']) - fraction(ref)) < 1e-10
        main.append(r)
        slow = v11.rows(f'data/slow_{group}/{i}.csv')
        high = v11.rows(f'data/higher_{group}/{i}.csv')
        assert [int(r['id']) for r in slow] == list(range(512))
        assert [int(r['id']) for r in high] == list(range(512))
        for order in ('3', '4'):
            inversions[order] += sum(int(x['inv' + order]) for x in high)
            x = [int(r['O' + order + '_chi']) for r in high]
            assert set(x) <= {-1, 0, 1}
            lo, hi = fraction(x), 100 * sum(v != 0 for v in x) / len(x)
            for key, actual in [('O' + order + '_chi', lo), ('O' + order + '_chi_upper', hi)]:
                assert abs(float(summaries[i][key]) - actual) < 1e-10, (i, key)
            x = [v if v >= 0 else int(b['ellipse_chi']) for v, b in zip(x, slow)]
            if all(t[0] == 2 for t in cfg['terms']):
                linear = v11.rows(f'data/linear_quad_main_{i}.csv')
                assert [int(r['id']) for r in linear] == list(range(512))
                assert [int(r['RF']) for r in linear] == [int(v == 1) for v in ref]
                x = [int(r['linear256']) for r in linear]
            result = compare(x, ref)
            assert abs(result['prediction_pct'] - float(summaries[i]['O' + order + '_hybrid'])) < 1e-10
            v11_rows.append(dict(id=i, source=group, model='O' + order + '_hybrid', **result))
        base = compare([int(r['V10slow']) for r in slow], ref)
        v11_rows.append(dict(id=i, source=group, model='V10slow', **base))
    for label, rows in [('all', main)] + [(s, [r for r in main if r['group'] == s]) for s in ('history', 'mixed', 'new')]:
        metrics.append(dict(group=label, **aggregate(rows)))
    write('V12_main_recomputed.csv', main)
    write('V12_main_metrics.json', metrics)
    write('V11_models_recomputed.csv', v11_rows)
    write('V11_models_metrics.json', {model: aggregate([r for r in v11_rows if r['model'] == model])
                                     for model in ('V10slow', 'O3_hybrid', 'O4_hybrid')})
    focus, focus_tasks, transitions = [], [], []
    focuscfg = v11.js('data/focus_protocol.json')
    fsumm = {int(r['id']): r for r in v11.rows('data/focus_summary.csv')}
    for i in focuscfg['ids']:
        cfg = cfgs[i]
        ref = v12.outcomes(f'data/reference_focus128/{i}.csv', 2048)
        assert v12.read(f'data/reference_focus128/{i}.csv') == v11.read(f'data/focus_rf128/{i}.csv')
        assert abs(fraction(ref) - float(fsumm[i]['rf'])) < 1e-10
        arrays = {}
        for method, steps in [('unified', n) for n in (2, 4, 8, 16, 32, 64, 128)] + [('ordinary', n) for n in (8, 16, 32, 64)]:
            folder = 'run' if method == 'unified' else 'ref'
            a = v12.outcomes(f'data/{folder}_{steps}/{i}.csv', 2048)
            arrays[method, steps] = a
            r = dict(id=i, label=cfg['label'], method=method, steps=steps,
                     O4_hybrid_pct=float(fsumm[i]['O4_hybrid']), **compare(a, ref))
            st = focus_stored[i, method, steps]
            for key, val in [('rf', r['reference_pct']), ('retention', r['prediction_pct']),
                             ('error', r['abs_error_pp']), ('agreement', r['retained_agreement_pct'])]:
                assert abs(float(st[key]) - val) < 1e-10, (i, method, steps, key)
            focus.append(r)
        for n in (2, 4, 8, 16, 32, 64):
            transitions.append(dict(id=i, from_steps=n, to_steps=n * 2,
                                    **compare(arrays['unified', n], arrays['unified', n * 2])))
        a = arrays['unified', 16]
        fp = [k for k in range(2048) if a[k] == 1 and ref[k] != 1]
        fn = [k for k in range(2048) if a[k] != 1 and ref[k] == 1]
        selected = sorted({0, 1, *(fp[:2]), *(fn[:2])})
        for k in selected:
            focus_tasks.append(dict(case=i, id=k, reason='first two controls + up to two disagreements of each sign',
                                    unified16=a[k], unified128=arrays['unified', 128][k], reference128=ref[k]))
    for r in sorted(main, key=lambda x: -x['abs_error_pp'])[:3]:
        i, cfg = r['id'], cfgs[r['id']]
        a = v12.outcomes(f'data/all_16_{cfg["source"]}/{i}.csv', 512)
        old = cfg['old_id'] if cfg['source'] == 'mixed' else i
        ref = v12.outcomes(f'data/reference_{cfg["source"]}/{old}.csv', 512)
        for k in [k for k in range(512) if (a[k] == 1) != (ref[k] == 1)][:4]:
            tasks.append(dict(case=i, id=k, reason='first four differing main-cohort IDs in three worst fraction cases',
                              unified16=a[k], reference128=ref[k]))
    write('V12_focus_recomputed.csv', focus)
    focusmetrics = [dict(method=method, steps=steps, **aggregate([r for r in focus if r['method'] == method and r['steps'] == steps]))
                    for method, steps in sorted({(r['method'], r['steps']) for r in focus})]
    write('V12_focus_metrics.json', focusmetrics)
    write('V12_focus_step_changes.csv', transitions)
    design = dict(archives=[v11.integrity, v12.integrity], focus=focus_tasks, main=tasks,
                  horizon_RF=1000, caps=[16, 64], rtol=2e-10, atol=2e-12,
                  scope='Purposefully difficult diagnostic sample, not a population test or fresh holdout',
                  adapter_sha256=sha((ROOT / 'src/three_phase_trap/external_spectral.py').read_bytes()),
                  backend_sha256=sha((ROOT / 'src/three_phase_trap/compiled_acceptance.py').read_bytes()))
    designpath = OUT / 'independent_RF_design.json'
    if designpath.exists():
        assert json.loads(designpath.read_text(encoding='utf-8')) == design
    else:
        write('independent_RF_design.json', design)
    summary = dict(status='PASS_DATA_AUDIT_WITH_SCIENTIFIC_LIMITS', archives=[v11.integrity, v12.integrity],
                   main=metrics[0], focus_16=next(r for r in focusmetrics if r['method'] == 'unified' and r['steps'] == 16),
                   v11_inverse_failures=dict(inversions), verified_V11_reference_cases=170,
                   starts_and_protocols_identical=True, reference_RF_source_identical=True,
                   new_V12_RF_rows=170 * 512 + 8 * 2048 * 11,
                   scope='All raw main/focus V12 outputs; V11 primary raw O3/O4/hybrid reconstruction; archived scripts not executed',
                   conclusions=['V12 full rotating equations are an exact coordinate transformation within the specified 2D RF model',
                                'Implemented unified.cpp is a full RF integrator, not the reduced H_eff',
                                'No H_eff retention outcomes or second-order canonical initial/aperture reconstruction supplied',
                                'Finite-cohort agreement does not certify all regimes, all particles or infinite time'])
    write('data_audit.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('WORST MAIN', json.dumps(sorted(main, key=lambda r: -r['abs_error_pp'])[:5], ensure_ascii=False))
    return v11, v12, cfgs, design


def numerical(v11, v12, cfgs, design):
    import time
    import numpy as np
    from scipy.integrate import solve_ivp
    sys.path.insert(0, str(ROOT / 'src'))
    from three_phase_trap.external_spectral import rf_model, centre_launch
    from three_phase_trap.counterrotating import centre_to_lab
    from three_phase_trap.compiled_acceptance import library, compiled_segment

    def starts(kind):
        return np.loadtxt(io.StringIO(v12.text(f'data/starts_{kind}.txt')))

    cohorts = {kind: starts(kind) for kind in ('focus', 'history', 'mixed', 'new')}
    short = []
    # Independent first-order Hamilton equations, including both choices of frame.
    for i in (3, 5, 78, 102, 103, 131, 147, 167):
        cfg = cfgs[i]
        terms = cfg['terms']
        phase = cfg['phase']
        model = rf_model(terms, phase)
        K = np.array([t[0] for t in terms])
        aa = np.array([complex(t[1], t[2]) for t in terms]) * np.exp(-1j * phase)
        bb = np.array([complex(t[3], t[4]) for t in terms]) * np.exp(1j * phase)
        candidates = [(abs(a), int(k), 1) for a, k in zip(aa, K)] + [(abs(b), int(k), -1) for b, k in zip(bb, K)]
        dom = max(candidates, key=lambda x: (x[0], x[2]))
        omega = dom[2] / dom[1]
        for k in (0, 1):
            c = centre_launch(terms, cfg['g'], cfg['eta'], cohorts['focus'][k], phase)
            lab, _ = centre_to_lab(model, c, 0., require_regular=False)
            y0 = np.asarray(lab, float)
            if np.linalg.norm(y0[:2]) >= 1:
                continue
            def rhs(t, y, om):
                z, p = complex(*y[:2]), complex(*y[2:4])
                fa = aa * np.exp(1j * (K * om - 1) * t)
                fb = bb * np.exp(1j * (K * om + 1) * t)
                dz = p - 1j * om * z
                dp = -np.conj(np.sum((fa + fb) * z ** (K - 1))) - 1j * om * p
                work = np.real(np.sum(1j * ((K * om - 1) * fa + (K * om + 1) * fb) * z ** K / K))
                return [dz.real, dz.imag, dp.real, dp.imag, work]
            def event(t, y):
                return 1 - y[0] ** 2 - y[1] ** 2
            event.terminal, event.direction = True, -1
            sols = [solve_ivp(lambda t, y: rhs(t, y, om), [0, 12 * 2 * np.pi], np.r_[y0, 0.],
                              method='DOP853', rtol=3e-12, atol=3e-14, max_step=.15,
                              dense_output=True, events=event) for om in (0., omega)]
            assert all(s.success for s in sols)
            t = np.linspace(0, min(s.t[-1] for s in sols), 401)
            a, b = [s.sol(t) for s in sols]
            z, v = a[0] + 1j * a[1], a[2] + 1j * a[3]
            w, p = b[0] + 1j * b[1], b[2] + 1j * b[3]
            coeff = aa[:, None] * np.exp(1j * (K[:, None] * omega - 1) * t) + bb[:, None] * np.exp(1j * (K[:, None] * omega + 1) * t)
            h = .5 * abs(p) ** 2 - omega * np.imag(np.conj(w) * p) + np.real(np.sum(coeff * w ** K[:, None] / K[:, None], axis=0))
            short.append(dict(case=i, id=k, omega=omega, horizon_RF=float(t[-1] / (2 * np.pi)),
                              position_residual=float(max(abs(z - w * np.exp(1j * omega * t)))),
                              velocity_residual=float(max(abs(v - p * np.exp(1j * omega * t)))),
                              Hamiltonian_work_residual=float(max(abs(h - h[0] - b[4])))))
    write('independent_rotating_equivalence.csv', short)
    library()  # Initialize compiler/cache before concurrent calls.
    jobs = [(kind, task, cap) for kind in ('focus', 'main') for task in design[kind] for cap in design['caps']]
    status = dict(retained=1, escaped=0, initial_exit=2, numerical_error=3)
    def one(spec):
        kind, task, cap = spec
        i, k = task['case'], task['id']
        cfg = cfgs[i]
        model = rf_model(cfg['terms'], cfg['phase'])
        c = centre_launch(cfg['terms'], cfg['g'], cfg['eta'], cohorts['focus' if kind == 'focus' else cfg['source']][k], cfg['phase'])
        lab, _ = centre_to_lab(model, c, 0., require_regular=False)
        if np.linalg.norm(lab[:2]) >= 1:
            code, reached = 2, 0.
        else:
            result, stats = compiled_segment(model, lab, 0., design['horizon_RF'], rtol=design['rtol'],
                                             atol=design['atol'], max_step_rf=1 / cap, samples_per_rf=1)
            code, reached = status[result.status], result.reached_period
        return dict(cohort=kind, case=i, id=k, cap=cap, reference128=task['reference128'],
                    unified16=task['unified16'], local_status=code, reached_RF=reached)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(one, jobs))
    write('independent_RF_outcomes.csv', results)
    lookup = {(r['cohort'], r['case'], r['id'], r['cap']): r for r in results}
    caps = design['caps']
    changes = sum(lookup[k + (caps[0],)]['local_status'] != lookup[k + (caps[1],)]['local_status']
                  for k in {(r['cohort'], r['case'], r['id']) for r in results})
    result = dict(status='COMPLETED_DIAGNOSTIC', short_integrations=2 * len(short),
                  short_states=len(short), long_integrations=len(results), seconds=time.monotonic() - started,
                  max_position_residual=max(r['position_residual'] for r in short),
                  max_velocity_residual=max(r['velocity_residual'] for r in short),
                  max_work_residual=max(r['Hamiltonian_work_residual'] for r in short),
                  cap_status_changes=changes, numeric_errors=sum(r['local_status'] == 3 for r in results),
                  comparison_by_cap=[dict(cap=cap, outcomes=sum(r['cap'] == cap for r in results),
                       disagreements_reference128=sum(r['cap'] == cap and (r['local_status'] == 1) != (r['reference128'] == 1) for r in results),
                       disagreements_unified16=sum(r['cap'] == cap and (r['local_status'] == 1) != (r['unified16'] == 1) for r in results)) for cap in caps],
                  qualification='Selection includes known numerical disagreements; cannot estimate population accuracy or guarantee a true fate for sensitive long trajectories')
    write('independent_numerical_audit.json', result)
    print(json.dumps(result, indent=2))


def normal_form(v11, v12, cfgs, design):
    """Solve in real-coordinate monomials, independently of archived eigenbasis code.

    This checks the first homological equation and the stated H2 bracket only;
    it does not integrate an effective retention model.
    """
    import itertools
    import numpy as np
    sys.path.insert(0, str(ROOT / 'src'))
    from three_phase_trap.external_spectral import rf_model, centre_launch
    from three_phase_trap.counterrotating import centre_to_lab
    starts = np.loadtxt(io.StringIO(v12.text('data/starts_focus.txt')))
    archived = defaultdict(list)
    for r in v12.rows('data/resolvent_individual.csv'):
        archived[int(r['id'])].append(r)
    result = []
    for i in (3, 5, 131):
        cfg = cfgs[i]
        terms, phase = cfg['terms'], cfg['phase']
        assert len(terms) == 2 and terms[0][0] == 2
        a = complex(terms[0][1], terms[0][2]) * np.exp(-1j * phase)
        b = complex(terms[1][3], terms[1][4]) * np.exp(1j * phase)
        n = int(terms[1][0])
        sigma, omega = 1 + n / 2, .5
        A = np.array([[0, omega, 1, 0], [-omega, 0, 0, 1],
                      [-a.real, a.imag, 0, omega], [a.imag, a.real, -omega, 0]])
        exponents = np.array([m for m in itertools.product(range(n + 1), repeat=4) if sum(m) == n])
        index = {tuple(m): k for k, m in enumerate(exponents)}
        L = np.zeros((len(index), len(index)), complex)
        V = np.zeros(len(index), complex)
        for col, m in enumerate(exponents):
            if m[2] == m[3] == 0:
                V[col] = b / n * math.comb(n, int(m[1])) * (1j ** int(m[1]))
            for j in range(4):
                if m[j] == 0:
                    continue
                for k in range(4):
                    new = m.copy()
                    new[j] -= 1
                    new[k] += 1
                    L[index[tuple(new)], col] += m[j] * A[j, k]
        operator = L + 1j * sigma * np.eye(len(index))
        S = np.linalg.solve(operator, -V)
        model = rf_model(terms, phase)
        X = np.array([centre_to_lab(model, centre_launch(terms, cfg['g'], cfg['eta'], s), 0.,
                                    require_regular=False)[0] for s in starts])
        monomials = np.prod(X[:, None, :] ** exponents[None, :, :], axis=2)
        grad = []
        for j in range(4):
            valid = exponents[:, j] > 0
            powers = exponents[valid].copy()
            powers[:, j] -= 1
            grad.append(np.prod(X[:, None, :] ** powers[None, :, :], axis=2) @ (S[valid] * exponents[valid, j]))
        grad = np.array(grad).T
        z = X[:, 0] + 1j * X[:, 1]
        v = b * z ** n / n
        residual = 1j * sigma * (monomials @ S) + np.sum(grad * (X @ A.T), axis=1) + v
        dV = b * z ** (n - 1)
        h2 = -.25 * np.real(grad[:, 2] * np.conj(dV) + grad[:, 3] * np.conj(1j * dV))
        old = sorted(archived[i], key=lambda r: int(r['start']))
        assert len(old) == len(X) == 2048
        reference = np.array([float(r['H2']) for r in old])
        row = dict(case=i, n=n, polynomial_dimension=len(index), states=len(X),
                   min_detuning=float(min(abs(1j * sigma + exponents @ np.linalg.eigvals(A)))),
                   coefficient_residual=float(max(abs(operator @ S + V))),
                   homological_residual=float(max(abs(residual))),
                   homological_relative_L2_residual=float(np.linalg.norm(residual) / np.linalg.norm(v)),
                   potential_expansion_residual=float(max(abs(monomials @ V - v))),
                   H2_difference_vs_archived=float(max(abs(h2 - reference))),
                   H2_relative_L2_difference=float(np.linalg.norm(h2 - reference) / np.linalg.norm(reference)))
        print('NORMAL_FORM', json.dumps(row), flush=True)
        # Cartesian monomials have larger cancellation than the source's
        # eigenbasis; judge against the scale of the forcing, not unit one.
        assert row['homological_relative_L2_residual'] < 1e-7 and row['H2_relative_L2_difference'] < 1e-8
        result.append(row)
    write('independent_normal_form.json', dict(status='PASS_FIRST_EQUATION_AND_H2_ONLY',
          method='Real Cartesian monomial operator; archived code instead uses eigenmode multinomials', cases=result,
          limitation='No proof of small generators, second-order reconstruction, long-time remainder or H_eff retention accuracy'))
    print(json.dumps(result, indent=2))


def refine(v11, v12, cfgs, design):
    import numpy as np
    sys.path.insert(0, str(ROOT / 'src'))
    from three_phase_trap.external_spectral import rf_model, centre_launch
    from three_phase_trap.counterrotating import centre_to_lab
    from three_phase_trap.compiled_acceptance import library, compiled_segment
    old = list(csv.DictReader((OUT / 'independent_RF_outcomes.csv').open(encoding='utf-8')))
    groups = defaultdict(dict)
    for r in old:
        groups[r['cohort'], int(r['case']), int(r['id'])][int(r['cap'])] = r
    selected = [k for k, v in groups.items() if v[16]['local_status'] != v[64]['local_status']
                or v[64]['local_status'] != v[64]['reference128']]
    protocol = dict(reason='Refine the eight states with cap disagreement or discrepancy against archived reference',
                    selected=selected, caps=[128, 256], rtol=2e-12, atol=2e-14,
                    parent_outcomes_sha256=sha((OUT / 'independent_RF_outcomes.csv').read_bytes()))
    write('independent_RF_refinement_design.json', protocol)
    starts = {kind: np.loadtxt(io.StringIO(v12.text(f'data/starts_{kind}.txt')))
              for kind in ('focus', 'history', 'mixed', 'new')}
    library()
    rows = []
    for cohort, i, k in selected:
        cfg = cfgs[i]
        model = rf_model(cfg['terms'], cfg['phase'])
        lab, _ = centre_to_lab(model, centre_launch(cfg['terms'], cfg['g'], cfg['eta'],
                      starts['focus' if cohort == 'focus' else cfg['source']][k]), 0., require_regular=False)
        for cap in protocol['caps']:
            result, _ = compiled_segment(model, lab, 0., 1000., rtol=protocol['rtol'], atol=protocol['atol'],
                                         max_step_rf=1 / cap, samples_per_rf=1)
            rows.append(dict(cohort=cohort, case=i, id=k, cap=cap, status=result.status,
                             reached_RF=result.reached_period, reference128=int(groups[cohort, i, k][64]['reference128'])))
    write('independent_RF_refinement.csv', rows)
    changes = sum(rows[k]['status'] != rows[k + 1]['status'] for k in range(0, len(rows), 2))
    write('independent_RF_refinement_audit.json', dict(states=len(selected), integrations=len(rows),
          cap128_vs256_status_changes=changes, numeric_errors=sum(r['status'] == 'numerical_error' for r in rows),
          qualification='Finite refinement cannot certify long-time fates. Archived RF128 is a comparison calculation, not an exact oracle.'))
    print('REFINEMENT', json.dumps(rows, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=DEFAULT_SOURCE)
    parser.add_argument('--numerical', action='store_true')
    parser.add_argument('--normal-form', action='store_true')
    parser.add_argument('--refine', action='store_true')
    args = parser.parse_args()
    packages = audit(args.source)
    if args.numerical:
        numerical(*packages)
    if args.normal_form:
        normal_form(*packages)
    if args.refine:
        refine(*packages)
