import subprocess as sp, pathlib as pl, re, csv
base=pl.Path(__file__).resolve().parents[1]
cache=base/'.git'/'theory_sources'
def git(*args):
    return sp.check_output(['git',*args],cwd=base)
def selected(p):
    if p.endswith(('/V10_general/provenance/V3_rf_scan.cpp','/dynamic_individual.csv','/dynamic_per_field.csv','/starts_holdout.txt','/V19_research/reproduce.sh','/V19_research/SHA256SUMS.txt','/V19_research/data/slow/v10_holdout/starts.txt','/V19_research/data/slow/v10_holdout/m1_32/102.csv','/V19_research/data/slow/v10_holdout/m1_32/103.csv','/V10_general/protocol.json','/model_comparison.csv','/geometry_mechanism_v2/radial_envelope_check.csv')):
        return True
    if p.startswith('outputs/long_time_confinement/v1/') and p.endswith('.csv') and ('analysis/' in p or 'review_controls/' in p or 'individual_outcomes/ablation_' in p): return True
    if p.startswith('output/retention_v19_ru/'):
        return p.endswith(('.md','.tex','.py','.csv'))
    if p.startswith('outputs/pra_counterrotating_multipoles/'):
        return p.endswith(('.md','.py','.cpp','.tex')) and 'provenance/' not in p
    if p.startswith('outputs/octupole_comparison_home/'):
        return p.endswith('.md') or ('/physical_verification_v10/' in p and p.endswith(('.csv','.py'))) or p.endswith('model_coefficients.json') and 'e6bf3a' in p
    if p.startswith('outputs/article_control_study/v6/'):
        return p.endswith(('.csv','protocol.json','analysis.json'))
    return (p.startswith(('outputs/geometry_mechanism/','outputs/long_time_confinement/')) and (p.endswith(('.md','.py','.tex')) or re.search(r'(summary|coefficients|harmonics|barriers).*csv$',p))) or p in ('article/long_time_confinement/manuscript.tex','paper_orchestra/manuscript/manuscript.tex','RESULTS_REPORT_RU.md','SUMMARY_ARTICLE_RU.md','REPORT_V5_PRA_RU.md')
def prepare():
    files={}
    for line in git('ls-tree','-r','1ca2d09').decode().splitlines():
        left,p=line.split('\t',1)
        if selected(p):
            files[p]=left.split()[-1]
    print(len(files),flush=True)
    pending=[h for p,h in files.items() if not (cache/p).exists()]
    if pending:
        sp.run(['git','-c','fetch.negotiationAlgorithm=noop','fetch','origin','--no-tags','--no-write-fetch-head','--recurse-submodules=no','--filter=blob:none','--stdin'],input=('\n'.join(set(pending))+'\n').encode(),cwd=base)
    for p,h in files.items():
        f=cache/p
        if not f.exists():
            f.parent.mkdir(exist_ok=True,parents=True)
            f.write_bytes(git('cat-file','blob',h))
        import hashlib
        data=f.read_bytes()
        assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==h
    with (base/'outputs/unified_retention_theory_audit/SOURCES.csv').open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['path_at_1ca2d09','git_blob'])
        w.writerows(files.items())
if __name__=='__main__':
    prepare()



