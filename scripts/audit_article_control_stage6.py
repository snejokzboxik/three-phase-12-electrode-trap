"""Verify completed cohort, inherited provenance, controls, links and hashes."""
from pathlib import Path
import sys,json,re,hashlib
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from three_phase_trap.long_rf_run import sha,write_json
OUT=ROOT/'outputs/article_control_study/v6'
def read(path):return json.loads(path.read_text(encoding='utf-8'))

def main():
    protocol=read(OUT/'protocol.json');completion=read(OUT/'completion.json');analysis=read(OUT/'analysis.json')
    assert not completion['unresolved'] and completion['complete']==14208
    assert completion['protocol_sha256']==analysis['protocol_sha256']==sha(OUT/'protocol.json')
    assert analysis['completion_sha256']==sha(OUT/'completion.json')
    assert all(analysis['primary_precision_pass'].values())
    assert protocol['runner_sha256']==sha(ROOT/'scripts/run_article_control_stage6.py')
    assert protocol['wrapper_sha256']==sha(ROOT/'src/three_phase_trap/compiled_acceptance.py')
    assert protocol['validation_sha256']==sha(OUT/'backend_validation.json')
    for path,expected in protocol['archive_config_sha256'].items():assert sha(ROOT/path)==expected
    archive={};counts=Counter()
    for case in protocol['cases']:
        path=OUT/'checkpoints'/f"{case['case_id']}.json";row=read(path)
        assert sha(path)==completion['checkpoints_sha256'][case['case_id']]
        assert row['complete'] and row['status'] in ('retained','escaped')
        assert row['physics_hash']==case['physics_hash']
        counts[row['origin']]+=1
        if row.get('origin_path'):archive[row['origin_path']]=row['origin_sha256']
    for path,expected in archive.items():assert sha(ROOT/path)==expected
    assert len(archive)==1028 and dict(counts)==analysis['provenance']
    native=read(OUT/'native_controls_corrected/config.json')
    assert native['source_sha256']==sha(ROOT/'scripts/validate_article_control_stage6.py')
    assert native['loader_sha256']==sha(ROOT/'scripts/run_v11_fem_checks.py')
    assert native['sampling_kernel_sha256']==sha(ROOT/'src/three_phase_trap/v11_native_sampling.py')
    for path,expected in native['input_sha256'].items():assert sha(ROOT/path)==expected
    scipy=read(OUT/'scipy_controls/config.json')
    assert scipy['source_sha256']==sha(OUT/'validation_driver_before_rotation_fix.py')
    assert scipy['reference_kernel_sha256']==sha(ROOT/'src/three_phase_trap/dimensionless_dynamics_v12.py')
    assert read(OUT/'scipy_controls/summary.json')['passed']
    assert read(OUT/'native_controls_corrected/summary.json')['complete']==12
    assert analysis['native_controls']['classification_agrees']==12
    assert read(OUT/'native_controls/REJECTED.json')['excluded_from_scientific_analysis']
    assert len(list((OUT/'N48_native_references').glob('*.json')))==12
    docs=[ROOT/'docs/ARTICLE_CONTROL_STAGE6_PROTOCOL_RU.md',ROOT/'docs/ARTICLE_CONTROL_STAGE6_RESULTS_RU.md',ROOT/'docs/ARTICLE_RESEARCH_PLAN_RU.md']
    links=0
    for doc in docs:
        for target in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf-8')):
            if re.match(r'[a-zA-Z]+:',target) or target.startswith('#'):continue
            target=target.split('#')[0]
            assert (doc.parent/target).resolve().exists(),(doc,target)
            links+=1
    sources=[ROOT/name for name in ('scripts/run_article_control_stage6.py','scripts/analyze_article_control_stage6.py',
        'scripts/build_compiled_acceptance.py','scripts/validate_compiled_acceptance.py','scripts/validate_article_control_stage6.py',
        'scripts/write_article_control_stage6_report.py','scripts/audit_article_control_stage6.py','scripts/run_v11_fem_checks.py',
        'src/three_phase_trap/compiled_acceptance.py','src/three_phase_trap/native/dop853_n48.cpp','src/three_phase_trap/native/SCIPY_NOTICE.txt',
        'tests/test_compiled_acceptance.py','tests/test_v11_native_loader.py','tests/test_article_control_stage6_statistics.py')]+docs
    artifacts={}
    total_bytes=0
    for path in sorted(OUT.rglob('*')):
        if not path.is_file() or path.name in ('run.lock','manifest.json') or path.suffix in ('.tmp','.dll'):continue
        artifacts[path.relative_to(OUT).as_posix()]=sha(path);total_bytes+=path.stat().st_size
    result=dict(passed=True,planned=14208,complete=14208,unresolved=0,archive_checkpoints_verified=len(archive),
                provenance=dict(counts),valid_scipy_controls=12,valid_native_controls=12,
                rejected_panel='native_controls; excluded from inference',verified_local_links=links,
                artifact_files=len(artifacts),artifact_bytes=total_bytes,artifacts_sha256=artifacts,
                sources_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
                local_binary='build/dop853_n48.dll omitted from version control; hash in build/build.json')
    write_json(OUT/'manifest.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('artifacts_sha256','sources_sha256')}),flush=True)

if __name__=='__main__':main()
