"""H: manifest-driven portable ZIP, clean extracted builds and release audit."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import shutil
import tempfile
import time
import zipfile
from pypdf import PdfReader
import build_manuscript as b
ROOT=b.ROOT;ART=b.ART;OUT=b.OUT;BASE=b.BASE
PACKAGE=ROOT/'output/overleaf_pra_counterrotating_multipoles'
ARCHIVE=ROOT/'output/article/pra_counterrotating_multipoles_sources.zip'
MANIFEST=OUT/'MANIFEST_SHA256_stage_H.json'


def scientific_review():
    audit=b.read(OUT/'analysis/build_audit.json');review=b.read(OUT/'analysis/visual_review.json')
    if review['status']!='PASS':raise RuntimeError('Visual review incomplete')
    for doc in audit['documents']:
        if review['documents'][doc['stem']]['PDF_sha256']!=doc['sha256'] or len(review['documents'][doc['stem']]['pages_reviewed'])!=doc['pages']:raise RuntimeError('Review is stale or pages missing')
        if b.sha(ROOT/doc['pdf'])!=doc['sha256'] or doc['warnings']:raise RuntimeError('Final PDF changed')
    return audit,review


def package():
    began=time.perf_counter();build,review=scientific_review();checks=b.source_checks()
    PACKAGE.mkdir(parents=True,exist_ok=True)
    files=[ART/x for x in ('main.tex','supplementary.tex','numbers.tex','references.bib','theory_identity.tex','theory_aperture.tex','theory_measure.tex','README.md','FIGURE_MANIFEST.csv','FIGURE_CAPTIONS_EN.md')]
    figures=list(csv.DictReader((ART/'FIGURE_MANIFEST.csv').open(encoding='utf-8')))
    files += [ART/x[k] for x in figures for k in ('pdf','svg','png')]
    files += sorted((ART/'tables').glob('*.tex'))+sorted(p for p in (ART/'data').iterdir() if p.is_file())
    for source in files:
        rel=source.relative_to(ART);target=PACKAGE/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
    for name in ('main','supplementary'):
        shutil.copyfile(ROOT/'tmp/pra_counterrotating_tex'/f'{name}.bbl',PACKAGE/f'{name}.bbl')
        shutil.copyfile(ROOT/'output/pdf'/f'pra_counterrotating_multipoles_{name}.pdf',PACKAGE/f'{name}.pdf')
    shutil.copyfile(BASE/'claims_audit.csv',PACKAGE/'claims_audit.csv')
    shutil.copyfile(OUT/'analysis/input_provenance.json',PACKAGE/'data/input_provenance.json')
    shutil.copyfile(OUT/'analysis/numbers_audit.json',PACKAGE/'data/numbers_audit.json')
    shutil.copyfile(OUT/'analysis/visual_review.json',PACKAGE/'data/visual_review.json')
    limitations='''# Scientific and release limits

- The exact aperture theorem concerns two pure opposite orders in the leading averaged Hamiltonian and identical centre states. It is not an exact RF theorem.
- The probability refers to the specified independent uniform-area disks. Saturation and fixed-centre/fixed-lab differences are retained.
- Full RF gain can reverse at stronger coupling; all reported negative contrasts remain in the supplied tables.
- Sampling CIs are pointwise paired scramble intervals. Numerical controls are separate empirical sensitivity measurements.
- Full FEM spectra need not be central. Four radii are FEM checked; the other thirteen archival radii remain MFS only.
- Native P4 and one-ULP launch sensitivity prevent an exact individual-fate claim for the selected disputed case.
- Device M3 has field-domain unknowns, especially 284/1024 for S full. It is a diagnostic with bounds, not a complete RF survival predictor.
- Only fifteen selected map nodes are production checked. Legacy binary/text starts differ at bit level; the comparison is not an isolated integrator error estimate.
- Long survival ends at 100000 RF with right censoring. No infinite-time trapping or universal tail law is inferred.
- R-D at 250 V is unresolved. The D comparison is not a universal or optimized performance ranking.
- Targeted literature access was abstract-only for three required sources. World priority is not claimed.
- Author metadata were not supplied. This is an author-review source release and has not been submitted to a journal.
'''
    (PACKAGE/'LIMITATIONS.md').write_text(limitations,encoding='utf-8')
    sourcefiles=sorted(p for p in PACKAGE.rglob('*') if p.is_file() and p.name!='SOURCE_MANIFEST_SHA256.json')
    manifest={p.relative_to(PACKAGE).as_posix():dict(bytes=p.stat().st_size,sha256=b.sha(p)) for p in sourcefiles}
    b.write(PACKAGE/'SOURCE_MANIFEST_SHA256.json',manifest)
    ARCHIVE.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(ARCHIVE,'w',zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for path in sorted(PACKAGE.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(PACKAGE).as_posix())
    # Compile ONLY the extracted archive. A new directory cannot inherit stale
    # aux/bbl/log files from the authoring or earlier build directories.
    clean=Path(tempfile.mkdtemp(prefix='pra_v5_clean_',dir=ROOT/'tmp'))
    with zipfile.ZipFile(ARCHIVE) as z:
        if z.testzip() is not None:raise RuntimeError('Corrupt source ZIP')
        for name in z.namelist():
            target=(clean/name).resolve()
            if not target.is_relative_to(clean.resolve()):raise RuntimeError('Unsafe archive path')
        z.extractall(clean)
    for rel,item in manifest.items():
        if b.sha(clean/rel)!=item['sha256']:raise RuntimeError('Extracted ZIP content differs')
    b.source_checks(clean);documents=[]
    for original in build['documents']:
        stem=original['stem'];record,pdf=b.compile_one(clean,clean/('build_'+stem),stem)
        text=lambda p:'\n'.join(x.extract_text() or '' for x in PdfReader(p).pages)
        if record['pages']!=original['pages'] or text(pdf)!=text(ROOT/original['pdf']):raise RuntimeError('Clean PDF page count/text differs')
        documents.append(dict(stem=stem,pages=record['pages'],no_warnings=True,text_matches_reviewed_PDF=True))
    audit=dict(stage='H',status='PASS_WITH_CLAIM_LIMITS',new_RF=0,new_FEM=0,
        documents=documents,figure_count=len(figures),main_figures=sum(x['role']=='main' for x in figures),supplement_figures=sum(x['role']=='supplement' for x in figures),
        source_checks=checks,number_audit=b.read(OUT/'analysis/numbers_audit.json'),every_page_visually_reviewed=True,
        clean_extracted_compile=True,archive=ARCHIVE.relative_to(ROOT).as_posix(),archive_sha256=b.sha(ARCHIVE),
        portable_files=len(manifest)+1,archive_bytes=ARCHIVE.stat().st_size,clean_directory=clean.relative_to(ROOT).as_posix(),
        wall_seconds=time.perf_counter()-began,author_metadata='not supplied, not invented',submission='not performed',
        limitations='output/overleaf_pra_counterrotating_multipoles/LIMITATIONS.md')
    b.write(OUT/'analysis/stage_H_audit.json',audit);b.write(ROOT/'output/article/pra_counterrotating_multipoles_package_audit.json',audit)
    print(json.dumps(audit,indent=2),flush=True)
    release_manifest(False)


def release_manifest(verify=False):
    files=set(p for p in OUT.rglob('*') if p.is_file() and p!=MANIFEST)
    files.update(p for p in ART.rglob('*') if p.is_file())
    files.update(p for p in PACKAGE.rglob('*') if p.is_file())
    files.update(p for p in (ROOT/'output/pra_counterrotating_review').rglob('*') if p.is_file())
    files.update(ROOT/'output/pdf'/f'pra_counterrotating_multipoles_{s}.pdf' for s in ('main','supplementary'))
    files.update([ARCHIVE,ROOT/'output/article/pra_counterrotating_multipoles_package_audit.json',BASE/'claims_audit.csv',ROOT/'.gitignore'])
    files.update(ROOT/'scripts/pra_counterrotating_multipoles'/name for name in ('prepare_manuscript_data.py','build_manuscript.py','package_manuscript.py'))
    actual={p.relative_to(ROOT).as_posix():dict(bytes=p.stat().st_size,sha256=b.sha(p)) for p in sorted(files) if '__pycache__' not in p.parts}
    if verify:
        if b.read(MANIFEST)!=actual:raise RuntimeError('H manifest differs')
        audit=b.read(OUT/'analysis/stage_H_audit.json')
        if b.sha(ARCHIVE)!=audit['archive_sha256']:raise RuntimeError('ZIP hash differs')
        provenance=b.read(OUT/'analysis/input_provenance.json')
        for item in provenance['inputs'].values():
            if b.sha(ROOT/item['path'])!=item['sha256']:raise RuntimeError('Frozen input differs at final verification')
    else:b.write(MANIFEST,actual)
    print(json.dumps(dict(status='PASS',manifest_files=len(actual),manifest_sha256=b.sha(MANIFEST))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');args=p.parse_args()
    if args.verify:release_manifest(True)
    else:package()
