"""Portable Overleaf export, clean isolated compile and source ZIP verification."""
from pathlib import Path
import re,shutil,json,zipfile,hashlib,subprocess
import pymupdf as fitz
ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'article/long_time_confinement';PACKAGE=ROOT/'output/overleaf_long_time_confinement'

def main():
    audit=json.loads((ROOT/'output/long_time_review/build_audit.json').read_text())
    assert all(not r['preview'] and not r['undefined_references'] and not r['overfull_boxes'] for r in audit)
    assert audit[0]['pages']<=12
    PACKAGE.mkdir(parents=True,exist_ok=True)
    files=[SOURCE/'manuscript.tex',SOURCE/'supplementary.tex',SOURCE/'numbers.tex',SOURCE/'references.bib',SOURCE/'README.txt',*sorted((SOURCE/'tables').glob('*.tex')),*sorted((SOURCE/'figures').glob('*.pdf'))]
    assert len(list((SOURCE/'figures').glob('*.pdf')))==5
    for source in files:
        rel=Path('main.tex') if source.name=='manuscript.tex' else source.relative_to(SOURCE)
        destination=PACKAGE/rel;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,destination)
    # Already generated bibliography makes a simple PDFLaTeX-only first build
    # possible; BibTeX remains available through the supplied .bib.
    shutil.copy2(ROOT/'tmp/long_time_tex/manuscript.bbl',PACKAGE/'main.bbl')
    text=(PACKAGE/'README.txt').read_text();text='OVERLEAF: main document = main.tex\nFor the separate supplement choose supplementary.tex as main document.\n\n'+text.replace('pdflatex manuscript.tex','pdflatex main.tex').replace('bibtex manuscript','bibtex main')
    (PACKAGE/'README.txt').write_text(text,encoding='utf-8')
    datadir=PACKAGE/'data';datadir.mkdir(exist_ok=True)
    for name in ['survival.csv','paired_contrasts.csv','late_losses.csv','ablation.csv','ablation_paired.csv','within_scheme_interventions.csv','ablation_exit_angles.csv','archive_vs_DOP853.csv','long_validation.csv','tail_fits.csv','coupling.csv','analytic_check.json']:
        shutil.copy2(ROOT/'outputs/long_time_confinement/v1/analysis'/name,datadir/name)
    for name in ['control_audit.json','R_curve_comparison.csv','D_voltage_endpoints.csv']:
        shutil.copy2(ROOT/'outputs/long_time_confinement/v1/review_controls'/name,datadir/name)
    for path in [PACKAGE/'main.tex',PACKAGE/'supplementary.tex']:
        text=path.read_text(encoding='utf-8')
        for pattern,extension in [(r'\\input\{([^}]+)\}','.tex'),(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',''),(r'\\bibliography\{([^}]+)\}','.bib')]:
            for ref in re.findall(pattern,text):
                target=PACKAGE/(ref if not extension or ref.endswith(extension) else ref+extension)
                assert target.is_file(),target
    # Compile only from the portable folder. Neither manuscript source tree
    # nor research-data paths can satisfy missing TeX dependencies here.
    build=ROOT/'tmp/long_time_package_build';build.mkdir(parents=True,exist_ok=True)
    pdflatex='C:/texlive/2026/bin/windows/pdflatex.exe'
    for stem,expected in [('main',audit[0]['pages']),('supplementary',audit[1]['pages'])]:
        for _ in range(2):
            r=subprocess.run([pdflatex,'-interaction=nonstopmode','-halt-on-error','-output-directory='+str(build),stem+'.tex'],cwd=PACKAGE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            assert r.returncode==0,r.stdout[-6000:]
        log=(build/(stem+'.log')).read_text(encoding='utf-8',errors='replace')
        assert not re.search(r'undefined|Overfull',log,re.I)
        with fitz.open(build/(stem+'.pdf')) as doc:
            assert len(doc)==expected
            assert not re.search(r'pending|TBD|\?\?', ''.join(p.get_text() for p in doc),re.I)
    paths=sorted(p for p in PACKAGE.rglob('*') if p.is_file() and p.name!='SOURCE_MANIFEST.json')
    manifest={p.relative_to(PACKAGE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (PACKAGE/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=ROOT/'output/article/long_time_confinement_sources.zip';archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(PACKAGE.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(PACKAGE).as_posix())
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    result=dict(overleaf_folder=str(PACKAGE.relative_to(ROOT)),archive=str(archive.relative_to(ROOT)),archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),files=len(manifest)+1,main_pages=audit[0]['pages'],supplementary_pages=audit[1]['pages'],isolated_compile_passed=True)
    (ROOT/'output/article/long_time_confinement_package_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
