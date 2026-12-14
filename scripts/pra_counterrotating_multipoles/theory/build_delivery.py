"""Compile, render, test and audit the stage B note; record visual QC only after inspection."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
THEORY=ROOT/"scripts/pra_counterrotating_multipoles/theory"
OUT=ROOT/"outputs/pra_counterrotating_multipoles/v5/analysis/theory"
BUILD=ROOT/"tmp/pdfs/pra_v5_B/delivery_build"
PDF=ROOT/"output/pdf/pra_counterrotating_theory.pdf"
POPPLER=Path("C:/Users/markf/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin")
MANIFEST=OUT/"MANIFEST_SHA256_theory.json"
AUDIT=OUT/"delivery_audit.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,sort_keys=True)+"\n",encoding="utf-8")


def tool(name):
    known=POPPLER/f"{name}.exe"
    if known.exists():
        return str(known)
    found=shutil.which(name)
    if found is None:
        raise RuntimeError(f"Missing PDF tool: {name}")
    return found


def run(command):
    completed=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             text=True,encoding="utf-8",errors="replace")
    if completed.returncode:
        raise RuntimeError(completed.stdout[-6000:])
    return completed.stdout


def update_manifest():
    files=[*THEORY.glob("*.py"),THEORY/"general_derivation.tex",THEORY/"RUN_THEORY.md",
           ROOT/"NOVELTY_MATRIX.md",ROOT/"tests/test_counterrotating_theory.py",
           ROOT/"tests/test_pra_v5_design.py",ROOT/"outputs/pra_counterrotating_multipoles/v5/MANIFEST_SHA256.json",
           PDF,*[p for p in OUT.iterdir() if p.is_file() and p!=MANIFEST]]
    entries={p.relative_to(ROOT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(set(files))}
    write_json(MANIFEST,entries)


def check_manifest():
    entries=json.loads(MANIFEST.read_text(encoding="utf-8"))
    for relative,expected in entries.items():
        path=(ROOT/relative).resolve()
        if not path.is_relative_to(ROOT.resolve()) or sha(path)!=expected["sha256"] or path.stat().st_size!=expected["bytes"]:
            raise RuntimeError(f"Stage B artifact differs: {relative}")
    return entries


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--record-visual-qc",action="store_true")
    mode.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if args.check:
        entries=check_manifest()
        audit=json.loads(AUDIT.read_text(encoding="utf-8"))
        print(json.dumps(dict(status=audit["status"],manifest_files=len(entries),pages=audit["pages"],
                              tests_passed=audit["tests_passed"],visual_QC=audit["visual_QC"]),indent=2))
        return
    if args.record_visual_qc:
        check_manifest()
        audit=json.loads(AUDIT.read_text(encoding="utf-8"))
        if sha(PDF)!=audit["pdf_sha256"]:
            raise RuntimeError("Rendered PDF changed before visual QC")
        audit.update(status="PASS",visual_QC="PASS_after_explicit_page_and_plot_inspection",
                     visually_reviewed_pages=list(range(1,audit["pages"]+1)))
        write_json(AUDIT,audit)
        update_manifest()
        print(json.dumps(audit,indent=2))
        return
    if not (OUT/"theory_audit.json").exists():
        raise RuntimeError("Run run_theory.py first")
    BUILD.mkdir(parents=True,exist_ok=True)
    pdflatex=Path("C:/texlive/2026/bin/windows/pdflatex.exe")
    for _ in range(2):
        run([str(pdflatex),"-interaction=batchmode","-halt-on-error",
             "-output-directory="+str(BUILD),str(THEORY/"general_derivation.tex")])
    log=(BUILD/"general_derivation.log").read_text(encoding="utf-8",errors="replace")
    bad=[line for line in log.splitlines() if re.search(r"Overfull|undefined|multiply defined|Rerun to get cross",line,re.I)]
    if bad:
        raise RuntimeError(str(bad))
    PDF.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(BUILD/"general_derivation.pdf",PDF)
    info=run([tool("pdfinfo"),str(PDF)])
    pages=int(re.search(r"^Pages:\s+(\d+)",info,re.M).group(1))
    run([tool("pdftotext"),"-enc","UTF-8",str(PDF),str(BUILD/"proof.txt")])
    text=(BUILD/"proof.txt").read_text(encoding="utf-8")
    if "??" in text or not all(word in text for word in ("Strict aperture criterion","References","quadrature")):
        raise RuntimeError("Incomplete theory PDF")
    run([tool("pdftoppm"),"-png","-scale-to","1400",str(PDF),str(BUILD/"page")])
    images=sorted(BUILD.glob("page-*.png"))
    if len(images)!=pages:
        raise RuntimeError("Missing rendered pages")
    tests=run([sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider","--tb=short",
               "tests/test_pra_v5_design.py","tests/test_counterrotating_theory.py"])
    (OUT/"tests.log").write_text(tests,encoding="utf-8")
    count=int(re.search(r"(\d+) passed",tests).group(1))
    audit=dict(status="PENDING_VISUAL_QC",stage="B",pages=pages,rendered_pages=len(images),
               pdf_path=PDF.relative_to(ROOT).as_posix(),pdf_sha256=sha(PDF),
               rendered_page_sha256={p.name:sha(p) for p in images},
               source_tex_sha256=sha(THEORY/"general_derivation.tex"),
               undefined_or_overfull_log_lines=bad,tests_passed=count,visual_QC="pending",RF_FEM_trajectory_runs=0)
    write_json(AUDIT,audit)
    update_manifest()
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
