"""Check a materialized PaperOrchestra package and optionally typeset its proof."""
from pathlib import Path
import argparse,csv,hashlib,json,os,re,shutil,subprocess,sys

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=ROOT/'paper_orchestra';RAW=PACKAGE/'trap_materials';TEMPLATE=PACKAGE/'templates/pre'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--compile',action='store_true');args=parser.parse_args()
    for path in [RAW/'idea_sparse.md',RAW/'experimental_log.md',RAW/'figures/info.json',TEMPLATE/'template.tex',TEMPLATE/'guidelines.md']:
        assert path.is_file() and path.stat().st_size>0,path
    source=read(RAW/'source_index.json')
    for entry in source['files']:
        assert sha(ROOT/entry['source'])==sha(PACKAGE/entry['destination'])==entry['sha256'],entry
    for entry in source['source_documents']:assert sha(ROOT/entry['path'])==entry['sha256']
    ledger=read(RAW/'claim_ledger.json')
    for cell in ledger['cells']:
        path=RAW/cell['packaged_source'];assert sha(path)==cell['source_sha256']
        with path.open(encoding='utf-8',newline='') as stream:rows=list(csv.DictReader(stream))
        row=rows[cell['csv_data_row_zero_based']]
        assert all(row[k]==str(v) for k,v in cell['selector'].items())
        assert float(row[cell['column']])==cell['raw_value']
        assert float(row[cell['column']])*cell['scale']==cell['value']
    from PIL import Image
    main_figures=read(RAW/'figures/info.json');supporting=read(RAW/'figures/supporting_info.json')
    assert len(main_figures)==8 and len(supporting)==5
    images=[]
    for entry in main_figures+supporting:
        assert isinstance(entry['name'],str) and entry['name'].endswith('.png') and len(entry['caption'])>100
        path=RAW/'figures'/entry['name']
        with Image.open(path) as im:
            assert min(im.size)>=400,entry['name']
            images.append(dict(name=entry['name'],width=im.width,height=im.height))
            im.verify()
    template=(TEMPLATE/'template.tex').read_text()
    assert r'\documentclass[aps,pre,reprint,' in template
    assert r'\bibliography{references}' in template and r'\begin{abstract}' in template
    assert sha(TEMPLATE/'references.bib')==sha(RAW/'verified_references.bib')
    keys=re.findall(r'@\w+\{([^,]+),',(TEMPLATE/'references.bib').read_text())
    assert len(keys)==len(set(keys))==4
    links=0
    for path in (PACKAGE/'README_RU.md',RAW/'idea_sparse.md',TEMPLATE/'guidelines.md'):
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            if re.match(r'[a-zA-Z]+:',target) or target.startswith('#'):continue
            assert (path.parent/target.split('#')[0]).resolve().exists(),(path,target)
            links+=1
    result=dict(passed=True,source_copies_verified=len(source['files']),claim_cells_verified=len(ledger['cells']),
        main_figures=8,supporting_figures=5,figure_dimensions=images,verified_local_links=links,seed_bibliography_entries=4,
        input_language='English',journal_target='Physical Review E, Regular Article, working target',API_calls=0,trajectory_runs=0)
    if args.compile:
        pdflatex=shutil.which('pdflatex');bibtex=shutil.which('bibtex');pdftoppm=shutil.which('pdftoppm')
        pdfinfo=shutil.which('pdfinfo');pdftotext=shutil.which('pdftotext')
        if not all((pdflatex,bibtex,pdftoppm,pdfinfo,pdftotext)):raise RuntimeError('Need TeX tools and Poppler (pdftoppm, pdfinfo, pdftotext) on PATH')
        output=ROOT/'output/pdf';output.mkdir(parents=True,exist_ok=True)
        preview=PACKAGE/'preview';qa=preview/'qa';qa.mkdir(exist_ok=True)
        cmd=[pdflatex,'-interaction=nonstopmode','-halt-on-error','-output-directory=../../output/pdf','pre_layout_check.tex']
        logs=[]
        def run(argv,cwd,env=None):
            completed=subprocess.run(argv,cwd=cwd,env=env,capture_output=True,text=True,errors='replace',timeout=120)
            logs.append(dict(command=argv,exit_code=completed.returncode,stdout=completed.stdout,stderr=completed.stderr))
            if completed.returncode:raise RuntimeError(completed.stdout[-5000:]+'\n'+completed.stderr[-1000:])
            return completed
        run(cmd,preview)
        environment=os.environ.copy();environment['BIBINPUTS']=str(TEMPLATE)+os.pathsep
        run([bibtex,'pre_layout_check'],output,environment)
        run(cmd,preview);run(cmd,preview)
        log=(output/'pre_layout_check.log').read_text(encoding='utf-8',errors='replace')
        forbidden=[r'Overfull \hbox',r'Overfull \vbox','There were undefined','undefined on input line','Missing character:']
        assert not any(pattern in log for pattern in forbidden),'Unresolved reference or layout warnings'
        run([pdftoppm,'-r','120','-png','pre_layout_check.pdf','../../paper_orchestra/preview/qa/page'],output)
        pdf=output/'pre_layout_check.pdf'
        info=run([pdfinfo,'pre_layout_check.pdf'],output).stdout
        pages=int(re.search(r'Pages:\s+(\d+)',info).group(1));assert pages>0
        text=run([pdftotext,'-layout','pre_layout_check.pdf','-'],output).stdout
        assert '1775/2048' in text and '531' in text and '013820' in text
        rendered=sorted(qa.glob('page-*.png'));assert len(rendered)==pages
        write(preview/'build_log.json',dict(runs=logs,pdf_sha256=sha(pdf)))
        result['typesetting']=dict(passed=True,pdf_path=pdf.relative_to(ROOT).as_posix(),pages=pages,
                                  pdf_sha256=sha(pdf),undefined_references=False,overfull_boxes=False,
                                  rendered_pages=[x.relative_to(PACKAGE).as_posix() for x in rendered],visual_review='pending')
        review_file=preview/'visual_review.json'
        if review_file.exists():
            review=read(review_file)
            actual={x.name:sha(x) for x in rendered}
            if review.get('reviewed') is True and review['rendered_sha256']==actual:
                result['typesetting']['visual_review']='passed; rendered pages identical to visually inspected pages'
    elif (PACKAGE/'package_manifest.json').exists():
        previous=read(PACKAGE/'package_manifest.json')
        if previous.get('typesetting'):
            proof=previous['typesetting'];assert sha(ROOT/proof['pdf_path'])==proof['pdf_sha256']
            result['typesetting']=proof
    files={}
    excluded={'.runtime','.venv','.python','.tools','.cache','drafts','__pycache__','.git'}
    for directory,dirs,names in os.walk(PACKAGE):
        dirs[:]=sorted(name for name in dirs if name not in excluded)
        for name in sorted(names):
            if name in ('package_manifest.json','.env'):continue
            path=Path(directory)/name
            files[path.relative_to(PACKAGE).as_posix()]=sha(path)
    result['files_sha256']=files;result['file_count']=len(files)
    result['preparation_script_sha256']=sha(ROOT/'scripts/prepare_paper_orchestra_materials.py')
    result['validation_script_sha256']=sha(Path(__file__))
    write(PACKAGE/'package_manifest.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('files_sha256','figure_dimensions')}),flush=True)

if __name__=='__main__':main()
