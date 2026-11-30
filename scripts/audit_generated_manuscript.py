"""Mechanical checks and page renders for a generated manuscript, not peer review."""
from pathlib import Path
import argparse,hashlib,json,re


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tex',type=Path,required=True)
    parser.add_argument('--pdf',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--render',action='store_true')
    args=parser.parse_args()
    source=args.tex.resolve();pdf=args.pdf.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    tex=source.read_text(encoding='utf-8')
    # Ignore TeX comments, including escaped percent signs in numerical results.
    body=re.sub(r'(?<!\\)%[^\n]*','',tex)
    bib_paths=[source.parent/(name.strip()+'.bib') for group in re.findall(r'\\bibliography\{([^}]+)\}',body) for name in group.split(',')]
    bib='\n'.join(path.read_text(encoding='utf-8') for path in bib_paths if path.is_file())
    bib_keys=re.findall(r'@(?!(?:comment|string|preamble)\b)\w+\s*\{\s*([^,\s]+)',bib,re.I)
    cited={key.strip() for group in re.findall(r'\\cite\w*\*?(?:\[[^\]]*\])*\{([^}]+)\}',body) for key in group.split(',')}
    labels=re.findall(r'\\label\{([^}]+)\}',body)
    refs=set(re.findall(r'\\(?:eqref|ref|autoref)\{([^}]+)\}',body))
    graphics=re.findall(r'\\includegraphics\*?(?:\[[^\]]*\])?\{([^}]+)\}',body)
    missing_graphics=[];graphic_hashes={}
    for name in graphics:
        candidates=[source.parent/name,source.parent/'figures'/name]
        if not Path(name).suffix:candidates=[p.with_suffix(ext) for p in candidates for ext in ('.pdf','.png','.jpg','.eps')]
        found=next((p for p in candidates if p.is_file()),None)
        if found:graphic_hashes[name]=sha(found)
        else:missing_graphics.append(name)
    import pymupdf
    document=pymupdf.open(pdf);text='\n'.join(page.get_text() for page in document)
    rendered=[]
    if args.render:
        render_dir=out/'pages';render_dir.mkdir(exist_ok=True)
        for i,page in enumerate(document):
            target=render_dir/f'page-{i+1:02}.png'
            page.get_pixmap(dpi=120,alpha=False).save(target)
            rendered.append(str(target))
    (out/'extracted_text.txt').write_text(text,encoding='utf-8')
    problems=dict(missing_bibliography_files=[str(p) for p in bib_paths if not p.is_file()],
        unresolved_citation_keys=sorted(cited-set(bib_keys)-{'*'}),
        duplicate_bibliography_keys=sorted(k for k in set(bib_keys) if bib_keys.count(k)>1),
        unresolved_reference_labels=sorted(refs-set(labels)),
        duplicate_labels=sorted(k for k in set(labels) if labels.count(k)>1),
        missing_graphics=missing_graphics,
        unresolved_PDF_markers=bool(re.search(r'\[\s*\?\s*\]|\?\?',text)))
    log_paths=list(source.parent.glob('*.log'))
    warnings={p.name:[line for line in p.read_text(encoding='utf-8',errors='replace').splitlines()
                         if any(s in line for s in ('Overfull','undefined','Missing character:'))] for p in log_paths}
    report=dict(mechanical_checks_passed=not any(problems.values()),problems=problems,
        source=str(source),source_sha256=sha(source),pdf=str(pdf),pdf_sha256=sha(pdf),pages=len(document),
        bibliography_entries=len(bib_keys),cited_entries=len(cited),figures_used=graphics,figure_sha256=graphic_hashes,
        rendered_pages=rendered,TeX_log_warnings=warnings,
        scientific_content_review='Requires comparison with the numerical log and primary literature; not inferred from mechanical checks',
        primary_count_tokens={number:number in text for number in ('1775','2048','467','1239')})
    (out/'mechanical_checks.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('figure_sha256','rendered_pages')},indent=2,ensure_ascii=False))
    return 0 if report['mechanical_checks_passed'] else 1


if __name__=='__main__':raise SystemExit(main())
