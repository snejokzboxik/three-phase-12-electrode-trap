"""Record/verify the exact locally merged sources, analyses and documentation."""
import argparse
import json
from merge_external_research2 import ROOT, OUT, sha, verify, write


def main(check=False):
    verify()
    target = OUT / 'MERGE_MANIFEST.json'
    if check:
        manifest = json.loads(target.read_text(encoding='utf-8'))
        for name, row in manifest['files'].items():
            p = (ROOT / name).resolve()
            if not p.is_relative_to(ROOT) or sha(p.read_bytes()) != row['sha256'] or p.stat().st_size != row['bytes']:
                raise ValueError('Merged file changed: ' + name)
        print('PASS: merged sources, analysis and documentation:', len(manifest['files']))
        return
    paths = [OUT / 'IMPORT_MANIFEST.json', OUT / 'README_RU.md',
             ROOT / 'README.md', ROOT / 'SUMMARY_ARTICLE_RU.md', ROOT / 'REPORT_V5_PRA_RU.md',
             ROOT / 'outputs/pra_counterrotating_multipoles/README_RU.md',
             ROOT / 'docs/PRA_NEW_DATA_MERGE2_REPORT_RU.md',
             ROOT / 'src/three_phase_trap/refined_averaging.py',
             ROOT / 'src/three_phase_trap/external_spectral.py',
             ROOT / 'src/three_phase_trap/counterrotating.py',
             ROOT / 'src/three_phase_trap/compiled_acceptance.py',
             ROOT / 'src/three_phase_trap/dimensionless_dynamics_v12.py',
             ROOT / 'scripts/merge_external_research2.py', ROOT / 'scripts/plot_external_research2.py',
             ROOT / 'scripts/finalize_research2_merge.py',
             ROOT / 'tests/test_refined_averaging.py', ROOT / 'tests/test_research2_import.py',
             ROOT / 'tests/test_external_spectral.py', ROOT / 'tests/test_counterrotating_launch.py',
             ROOT / 'tests/test_counterrotating_events.py', ROOT / 'tests/test_counterrotating_theory.py',
             ROOT / 'tests/test_counterrotating_synthetic.py',
             ROOT / 'article/pra_counterrotating_multipoles/refinement_results.tex',
             ROOT / 'article/pra_counterrotating_multipoles/README.md',
             ROOT / 'outputs/pra_counterrotating_multipoles/v5/synthetic/MANIFEST_SHA256_stage_D.json',
             ROOT / 'outputs/pra_counterrotating_multipoles/v5/synthetic/analysis/individual_outcomes.csv',
             ROOT / 'outputs/pra_counterrotating_multipoles/external_v6_v10/analysis/V5_transfer_replicates.csv']
    paths += sorted(p for p in (OUT / 'analysis').rglob('*') if p.is_file())
    files = {p.relative_to(ROOT).as_posix(): dict(sha256=sha(p.read_bytes()), bytes=p.stat().st_size) for p in paths}
    write('MERGE_MANIFEST.json', dict(schema=1, files=files,
          scope='Exact local merge; original imported bytes verified through IMPORT_MANIFEST; no publication or refit'))
    main(check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    main(parser.parse_args().verify)
