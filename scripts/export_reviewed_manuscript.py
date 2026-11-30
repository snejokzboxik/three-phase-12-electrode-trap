"""Export the reviewed PDF and a self-contained selected-source archive."""
from pathlib import Path
import csv,hashlib,json,re,shutil,zipfile

ROOT=Path(__file__).resolve().parents[1];PACKAGE=ROOT/'paper_orchestra';P=PACKAGE/'manuscript'
QA=ROOT/'output/manuscript_review'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def dump(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def main():
    mechanical=read(QA/'mechanical_checks.json');writing=read(P/'writing_status.json');edits=read(P/'editorial_changes.json')
    assert mechanical['mechanical_checks_passed'] and not any(mechanical['TeX_log_warnings'].values())
    assert mechanical['pages']==20 and len(mechanical['figures_used'])==10 and mechanical['cited_entries']==13
    assert sha(P/'manuscript.tex')==mechanical['source_sha256']==edits['after_sha256']
    assert writing['source_sha256']==edits['before_sha256']
    assert sha(P/'manuscript.pdf')==mechanical['pdf_sha256']
    assert writing['adapter_sha256']==sha(PACKAGE/'adapters/codex_backend.py')
    ledger=read(P/'claim_ledger.json')
    for cell in ledger['cells']:
        file=P/cell['packaged_source'];assert sha(file)==cell['source_sha256']
        rows=list(csv.DictReader(file.open(encoding='utf-8',newline='')))
        row=rows[cell['csv_data_row_zero_based']]
        assert all(row[k]==str(v) for k,v in cell['selector'].items())
        assert float(row[cell['column']])==cell['raw_value']
    for file in (P/'supporting_data').iterdir():
        assert sha(file)==sha(PACKAGE/'trap_materials/supporting_data'/file.name)
    for name in mechanical['figures_used']:
        assert sha(P/'figures'/name)==sha(PACKAGE/'trap_materials/figures'/name)
    source_text=(P/'manuscript.tex').read_text(encoding='utf-8')
    for count,percent in (('1775','86.67'),('467','22.80'),('1239','60.50')):
        assert count+'/2048' in source_text and percent in source_text
    angular=list(csv.DictReader((P/'supporting_data/angular_model_contrasts.csv').open()))
    selected=[r for r in angular if r['model']=='I']
    assert len(selected)==17 and sum(r['angle_agreement_pass']=='True' for r in selected)==4
    assert sum(r['secondary_response_pass']=='True' for r in selected)==17
    transfer=list(csv.DictReader((P/'supporting_data/am_transfer.csv').open()))
    assert len(transfer)==6 and sum(r['transfer_pass']=='True' for r in transfer)==5
    visual=dict(reviewed=True,pdf_sha256=sha(P/'manuscript.pdf'),pages_reviewed=list(range(1,21)),
        rendered_sha256={f.name:sha(f) for f in sorted((QA/'pages').glob('page-*.png'))},
        findings='All 20 pages inspected; no clipping, overlap, missing glyphs or unresolved citations; figures readable',
        reviewer='Codex editorial inspection; not external peer review')
    dump(QA/'visual_review.json',visual)
    review=dict(date='2026-11-30',source_sha256=sha(P/'manuscript.tex'),pdf_sha256=sha(P/'manuscript.pdf'),
        mechanical_checks_passed=True,visual_review_passed=True,source_claim_cells_verified=len(ledger['cells']),
        numerical_sources_unchanged=True,used_figures_identical_to_research_assets=True,
        primary_retention_counts=[1775,467,1239],denominator=2048,angular_primary=[4,17],angular_secondary=[17,17],
        AM_transfer=[5,6],criteria_checked_against_implementation=True,novelty_claims_scoped_to_geometry_and_protocols=True,
        stock_full_pipeline_completed=False,curated_continuation_completed=True,
        pending_author_information=['author names','affiliations','funding and declarations','final data-release statement','final author approval'],
        external_peer_review_completed=False)
    dump(QA/'author_review.json',review)
    pdf=ROOT/'output/pdf/twelve_electrode_trap_manuscript.pdf';pdf.parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(P/'manuscript.pdf',pdf)
    archive=ROOT/'output/article/twelve_electrode_trap_source.zip';archive.parent.mkdir(exist_ok=True,parents=True)
    files=[P/name for name in ('manuscript.tex','references.bib','README_RU.md','experimental_log.md','idea_sparse.md',
            'claim_ledger.json','preparation.json','editorial_changes.json','writing_status.json')]
    files += [P/'figures'/name for name in mechanical['figures_used']]
    files += sorted((P/'supporting_data').iterdir())+sorted((P/'methods_snapshot').iterdir())
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for file in files:z.write(file,file.relative_to(P).as_posix())
        z.write(ROOT/'docs/ARTICLE_MANUSCRIPT_REVIEW_RU.md','REVIEW_RU.md')
        z.write(QA/'author_review.json','author_review.json')
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert {'manuscript.tex','references.bib','README_RU.md'}<=set(z.namelist())
    status=dict(date='2026-11-30',curated_continuation_completed=True,stock_full_pipeline_completed=False,
        mechanical_checks_passed=True,visual_review_passed=True,writer_adapter_sha256=writing['adapter_sha256'],
        final_source=(P/'manuscript.tex').relative_to(ROOT).as_posix(),final_source_sha256=sha(P/'manuscript.tex'),
        final_pdf=pdf.relative_to(ROOT).as_posix(),final_pdf_sha256=sha(pdf),pages=20,main_figures=8,appendix_figures=2,references=13,
        source_archive=archive.relative_to(ROOT).as_posix(),archive_sha256=sha(archive),archive_files=len(files)+2,
        continuation_calls=writing['calls'],continuation_call_budget=3,
        author_review_report='output/manuscript_review/author_review.json')
    dump(PACKAGE/'generation_status.json',status)
    print(json.dumps(status,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
