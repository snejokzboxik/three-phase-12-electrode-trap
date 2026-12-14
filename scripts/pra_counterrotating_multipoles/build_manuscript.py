"""H: isolated REVTeX build, generated-number checks and per-page PDF renders.

Run with the bundled document Python (pypdf, Pillow); scientific plots are
prepared separately with the project's NumPy/SciPy environment.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from pypdf import PdfReader
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[2];ART=ROOT/'article/pra_counterrotating_multipoles';BASE=ROOT/'outputs/pra_counterrotating_multipoles/v5';OUT=BASE/'manuscript'
TEX=Path('C:/texlive/2026/bin/windows')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')


def theory_appendix():
    source=ROOT/'scripts/pra_counterrotating_multipoles/theory/general_derivation.tex';s=source.read_text(encoding='utf-8')
    headings=['Field convention and leading averaging','Two pure orders and the standing comparison','Aperture reachability in the averaged Hamiltonian','A uniform centre measure and its quadrature','Scope, verification and positioning']
    parts=[]
    for j in range(4):
        parts.append(s.split('\\section{'+headings[j]+'}',1)[1].split('\\section{'+headings[j+1]+'}',1)[0])
    pieces={'theory_identity.tex':parts[0]+'\n\\subsection{Two pure orders and the standing minimax}\n'+parts[1],
        'theory_aperture.tex':parts[2],'theory_measure.tex':parts[3]}
    for name,text in pieces.items():
        text=text.replace('\\begin{proof}','\\begin{vproof}').replace('\\end{proof}','\\end{vproof}')
        citekeys={'Wester':'Wester2009','Roberdel':'Roberdel2018','Park':'Park2026','Hasegawa':'Hasegawa2005'}
        text=re.sub(r'\\cite\{([^}]+)\}',lambda m:'\\cite{'+','.join(citekeys.get(k,k) for k in m.group(1).split(','))+'}',text)
        (ART/name).write_text('% Extracted from frozen B derivation; source SHA256 '+sha(source)+'\n'+text,encoding='utf-8')


def source_checks(folder=ART):
    manifest=list(csv.DictReader((folder/'FIGURE_MANIFEST.csv').open(encoding='utf-8')));used=set();alltex='\n'.join(p.read_text(encoding='utf-8') for p in folder.rglob('*.tex'))
    for path in folder.rglob('*.tex'):
        text=path.read_text(encoding='utf-8')
        for pattern,ext in [(r'\\input\{([^}]+)\}','.tex'),(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}',''),(r'\\bibliography\{([^}]+)\}','.bib')]:
            for ref in re.findall(pattern,text):
                target=folder/(ref if not ext or ref.endswith(ext) else ref+ext)
                if not target.is_file() or not target.resolve().is_relative_to(folder.resolve()):raise RuntimeError('Missing/external TeX dependency: '+ref)
                if 'includegraphics' in pattern:used.add(ref)
    expected={x['pdf'] for x in manifest}
    if used!=expected:raise RuntimeError(f'Figure manifest/use mismatch {used^expected}')
    trace=read(folder/'data/numbers_provenance.json');numbers=(folder/'numbers.tex').read_text(encoding='utf-8')
    macros=dict(re.findall(r'\\newcommand\{\\([A-Za-z]+)\}\{([^}]+)\}',numbers))
    for name,x in trace.items():
        if macros.get(name)!=x['formatted']:raise RuntimeError('Number macro drift: '+name)
    if re.search(r'(?i)\b(TODO|TBD|placeholder|pending)\b|\?\?',alltex):raise RuntimeError('Unfinished source text')
    # Claims and figure source hashes point to frozen scientific parents.
    provenance=read(OUT/'analysis/input_provenance.json')
    for key,x in provenance['inputs'].items():
        if sha(ROOT/x['path'])!=x['sha256']:raise RuntimeError('Source changed after number generation: '+key)
    for x in manifest:
        expectedhash=';'.join(provenance['inputs'][key]['sha256'] for key in x['source_keys'].split(';'))
        if x['source_sha256']!=expectedhash:raise RuntimeError('Figure source provenance differs')
    return dict(status='PASS',figure_sources=len(manifest),number_macros=len(macros),all_inputs_internal=True)


def run(command,cwd):
    r=subprocess.run(command,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
    if r.returncode:raise RuntimeError(r.stdout[-6500:])
    return r.stdout


def compile_one(folder,build,stem):
    build.mkdir(parents=True,exist_ok=True);shutil.copyfile(folder/'references.bib',build/'references.bib')
    command=[str(TEX/'pdflatex.exe'),'-interaction=nonstopmode','-halt-on-error','-file-line-error','-output-directory='+str(build),stem+'.tex']
    run(command,folder);run([str(TEX/'bibtex.exe'),stem],build);run(command,folder);run(command,folder)
    log=(build/(stem+'.log')).read_text(encoding='utf-8',errors='replace')
    warnings=[x for x in log.splitlines() if re.search(r'undefined|multiply defined|Rerun to get|Overfull|Missing character',x,re.I)]
    if warnings:raise RuntimeError(stem+': '+'\n'.join(warnings))
    pdf=build/(stem+'.pdf');doc=PdfReader(pdf);text='\n'.join(x.extract_text() or '' for x in doc.pages)
    if re.search(r'\?\?|\b(TODO|TBD|placeholder|pending)\b',text,re.I):raise RuntimeError('Unfinished PDF text')
    if stem=='main' and len(doc.pages)>12:raise RuntimeError('Main exceeds internal 12-page limit')
    fontinfo=run([shutil.which('pdffonts') or 'pdffonts',str(pdf)],folder)
    fontrows=fontinfo.splitlines()[2:]
    if not fontrows or any(' no ' in line[40:] for line in fontrows):
        # Unicode ToUnicode is desirable but not required for all mathematical
        # fonts; embedding itself is checked at its stable table position.
        if any(re.search(r'\sno\s+(?:yes|no)\s+(?:yes|no)\s+\d+\s+\d+\s*$',line) for line in fontrows):raise RuntimeError('Unembedded PDF font')
    return dict(stem=stem,pages=len(doc.pages),words=len(text.split()),warnings=warnings,fonts=fontinfo,sha256=sha(pdf)),pdf


def render(pdf,stem):
    folder=ROOT/'output/pra_counterrotating_review'/stem;folder.mkdir(parents=True,exist_ok=True)
    # Clear only our nonrecursive generated page images before a new render.
    for path in folder.glob('page-*.png'):path.unlink()
    run([shutil.which('pdftoppm') or 'pdftoppm','-png','-r','115',str(pdf),str(folder/'page')],ROOT)
    pages=sorted(folder.glob('page-*.png'));tiles=[]
    for j,path in enumerate(pages,1):
        im=Image.open(path).convert('RGB');im.thumbnail((340,470));tile=Image.new('RGB',(360,500),'#eeeeee');tile.paste(im,((360-im.width)//2,10));ImageDraw.Draw(tile).text((12,480),f'{stem}: {j}',fill='black');tiles.append(tile)
    sheet=Image.new('RGB',(1080,500*mathceil(len(tiles),3)),'white')
    for j,im in enumerate(tiles):sheet.paste(im,((j%3)*360,(j//3)*500))
    sheet.save(folder/'contact_sheet.png');return [p.relative_to(ROOT).as_posix() for p in pages]


def mathceil(n,d):return (n+d-1)//d


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args();began=time.perf_counter()
    theory_appendix();checks=source_checks();write(OUT/'analysis/source_checks.json',checks)
    if args.check_only:print(checks);return
    result=[]
    for stem in ('main','supplementary'):
        record,pdf=compile_one(ART,ROOT/'tmp/pra_counterrotating_tex',stem)
        target=ROOT/'output/pdf'/f'pra_counterrotating_multipoles_{stem}.pdf';target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(pdf,target)
        record['pdf']=target.relative_to(ROOT).as_posix();record['rendered_pages']=render(target,stem);result.append(record)
        print(stem,record['pages'],'pages; clean references/boxes; rendered',flush=True)
    write(OUT/'analysis/build_audit.json',dict(status='PASS',documents=result,source_checks=checks,wall_seconds=time.perf_counter()-began))


if __name__=='__main__':main()
