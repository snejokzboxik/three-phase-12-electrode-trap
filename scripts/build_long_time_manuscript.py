"""Build neutral LaTeX, enforce length/references, render every PDF page.

Use the existing local manuscript venv (PyMuPDF + Pillow), no model/API calls.
"""
from pathlib import Path
import subprocess,shutil,json,re,argparse
import pymupdf as fitz
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[1];SOURCE=ROOT/'article/long_time_confinement'

def main():
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');a=p.parse_args()
    build=ROOT/'tmp/long_time_tex';build.mkdir(parents=True,exist_ok=True)
    texbin=Path('C:/texlive/2026/bin/windows');pdflatex=str(texbin/'pdflatex.exe');bibtex=str(texbin/'bibtex.exe')
    if not Path(pdflatex).exists():pdflatex=shutil.which('pdflatex');bibtex=shutil.which('bibtex')
    verification=[]
    for stem in ['manuscript','supplementary']:
        command=[pdflatex,'-interaction=nonstopmode','-halt-on-error','-file-line-error','-output-directory='+str(build),stem+'.tex']
        def run(cmd,cwd=SOURCE):
            r=subprocess.run(cmd,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            if r.returncode:raise RuntimeError(r.stdout[-7000:])
        run(command)
        if stem=='manuscript':
            shutil.copy2(SOURCE/'references.bib',build/'references.bib')
            run([bibtex,stem],cwd=build)
        run(command);run(command)
        log=(build/(stem+'.log')).read_text(encoding='utf-8',errors='replace')
        unresolved=[line for line in log.splitlines() if re.search(r'undefined|multiply defined|Rerun to get cross',line,re.I)]
        overfull=[line for line in log.splitlines() if 'Overfull' in line]
        doc=fitz.open(build/(stem+'.pdf'));text='\n'.join(page.get_text() for page in doc)
        if unresolved:raise RuntimeError(str(unresolved))
        if not a.preview:
            assert not re.search(r'pending|TBD|TODO|\?\?',text,re.I),'Unfinished PDF text'
            assert stem!='manuscript' or len(doc)<=12,f'Main PDF {len(doc)} pages exceeds limit'
        folder=ROOT/('tmp/long_time_preview' if a.preview else 'output/long_time_review')/stem;folder.mkdir(parents=True,exist_ok=True)
        tiles=[]
        for i,page in enumerate(doc):
            path=folder/f'page_{i+1:02d}.png';page.get_pixmap(matrix=fitz.Matrix(1.45,1.45),alpha=False).save(path)
            im=Image.open(path).convert('RGB');im.thumbnail((350,520));tile=Image.new('RGB',(370,550),'#dddddd');tile.paste(im,((370-im.width)//2,20));ImageDraw.Draw(tile).text((12,530),f'{stem} / {i+1}',fill='black');tiles.append(tile)
        sheet=Image.new('RGB',(370*3,550*((len(tiles)+2)//3)),'white')
        for i,tile in enumerate(tiles):sheet.paste(tile,((i%3)*370,(i//3)*550))
        sheet.save(folder/'contact_sheet.png')
        destination=ROOT/('tmp/long_time_preview' if a.preview else 'output/pdf')/('long_time_confinement_'+stem+'.pdf');destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(build/(stem+'.pdf'),destination)
        verification.append(dict(file=str(destination.relative_to(ROOT)),pages=len(doc),words=len(text.split()),undefined_references=unresolved,overfull_boxes=overfull,rendered_pages=len(doc),preview=a.preview))
        print(stem,len(doc),'pages;',len(overfull),'overfull boxes',flush=True)
    path=ROOT/('tmp/long_time_preview/build_audit.json' if a.preview else 'output/long_time_review/build_audit.json');path.write_text(json.dumps(verification,indent=2)+'\n')

if __name__=='__main__':main()
