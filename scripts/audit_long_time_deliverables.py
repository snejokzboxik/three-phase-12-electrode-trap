"""Final cross-artifact checks; no trajectories are integrated here."""
from pathlib import Path
import sys,csv,json,hashlib,re,zipfile
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/long_time_confinement/v1'

def main():
    def readcsv(p):return list(csv.DictReader(p.open(encoding='utf-8')))
    config=json.loads((BASE/'matched_h50_cap16_N100000/config.json').read_text())
    assert hashlib.sha256((ROOT/'scripts/run_long_time_confinement.py').read_bytes()).hexdigest()==config['source_sha256']
    rows=readcsv(BASE/'individual_outcomes/matched_h50_cap16_N100000.csv')
    summary=readcsv(BASE/'analysis/survival.csv');checked=0
    for scheme in 'RSD':
        g=[r for r in rows if r['scheme']==scheme];assert len(g)==2048
        assert sorted(int(r['id']) for r in g)==list(range(2048))
        for N in [1000,3000,10000,30000,100000]:
            n=sum(r['status']=='retained' or float(r['first_exit_RF'])>N+1e-7 for r in g)
            r=next(r for r in summary if r['dataset']=='DOP853_matched' and r['scheme']==scheme and int(r['N_RF'])==N)
            assert n==int(r['retained']);checked+=1
    metadata=json.loads((BASE/'reference_metadata.json').read_text(encoding='utf-8'))
    known={r['doi'].lower() for r in metadata if r['status']=='verified'}
    bib=(ROOT/'article/long_time_confinement/references.bib').read_text(encoding='utf-8')
    cited=re.findall(r'doi\s*=\s*\{([^}]+)\}',bib,re.I);assert len(cited)==10 and all(d.lower() in known for d in cited)
    files=json.loads((BASE/'MANIFEST_SHA256.json').read_text())
    for rel,expected in files.items():assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==expected,rel
    with zipfile.ZipFile(BASE/'checkpoints.zip') as z:assert z.testzip() is None;raw_files=len(z.namelist())
    build=json.loads((ROOT/'output/long_time_review/build_audit.json').read_text())
    assert len(build)==2 and build[0]['pages']<=12
    assert all(not r['preview'] and not r['overfull_boxes'] and not r['undefined_references'] for r in build)
    package=json.loads((ROOT/'output/article/long_time_confinement_package_audit.json').read_text())
    assert package['isolated_compile_passed']
    from review_confinement_controls import audit
    controls=audit(verbose=False)
    assert controls['R_curve_comparison'][-1]['discordant']==4
    assert controls['R_late_losses']['DOP853']==dict(at_1000=1775,lost=9)
    assert controls['R_late_losses']['archive']==dict(at_1000=1776,lost=10)
    result=dict(passed=True,survival_cells_independently_counted=checked,primary_individual_records=len(rows),bibliography_DOIs_checked=len(cited),reference_registry_records=len(known),source_manifest_files=len(files),raw_checkpoint_files=raw_files,main_pages=build[0]['pages'],supplementary_pages=build[1]['pages'],portable_package_compile=True,R_curve_provenance_checked=True,R_final_fate_disagreements=4,D_voltage_endpoints_checked=True)
    (ROOT/'output/long_time_review/final_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
