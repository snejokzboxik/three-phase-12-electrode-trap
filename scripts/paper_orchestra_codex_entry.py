"""Install the local Codex transport before importing upstream writer agents."""
from pathlib import Path
import hashlib,json,os,runpy,sys
ROOT=Path(__file__).resolve().parents[1];PACKAGE=ROOT/'paper_orchestra';VENDOR=PACKAGE/'.runtime/paper-orchestra'
sys.path.insert(0,str(PACKAGE/'adapters'));sys.path.insert(0,str(VENDOR))
from codex_backend import install

if __name__=='__main__':
    cfg=json.loads((PACKAGE/'runtime_config.json').read_text(encoding='utf-8'))
    if cfg['provider']!='codex':raise RuntimeError('Codex entrypoint requires provider=codex')
    calls=os.environ.get('PAPER_ORCHESTRA_CALLS_DIR')
    if not calls:raise RuntimeError('Use scripts/run_paper_orchestra.py to create a distinct draft run')
    compatibility=PACKAGE/'cache_compatibility.json';prior=[]
    if compatibility.is_file():
        report=json.loads(compatibility.read_text(encoding='utf-8'))
        actual=hashlib.sha256((PACKAGE/'adapters/codex_backend.py').read_bytes()).hexdigest()
        if report.get('current_adapter_sha256')==actual:prior=report['compatible_prior_sha256s']
    install(calls,cfg['codex'],compatible_adapter_hashes=prior)
    runpy.run_path(str(VENDOR/'paper_writing_cli.py'),run_name='__main__')
