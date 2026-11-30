"""Local installation test: no model calls; Python network sockets blocked.

The Codex backend additionally checks normal CLI sign-in status (no token reads)
and the recorded result of the separately requested live probe.
"""
from pathlib import Path
import contextlib,hashlib,importlib,importlib.metadata as metadata,io,json,os,platform,shutil,socket,subprocess,sys

ROOT=Path(__file__).resolve().parents[1];PACKAGE=ROOT/'paper_orchestra';VENDOR=PACKAGE/'.runtime/paper-orchestra'
CHECKS=PACKAGE/'.runtime/smoke_checks'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')

def main():
    assert sys.version_info[:2]==(3,11),sys.version
    assert sys.prefix!=sys.base_prefix,'A dedicated virtual environment is required'
    assert not any('site-packages' in x and str(Path(sys.base_prefix)).lower() in x.lower() for x in sys.path),'Unexpected global site-packages'
    from dotenv import dotenv_values
    local=dotenv_values(PACKAGE/'.env')
    cfg=json.loads((PACKAGE/'runtime_config.json').read_text(encoding='utf-8'))
    configured={key:bool(local.get(key)) for key in ('GEMINI_API_KEY','SEMANTIC_SCHOLAR_API_KEY','VERTEX_AI_PROJECT','VERTEX_AI_LOCATION')}
    for key in ('GEMINI_API_KEY','SEMANTIC_SCHOLAR_API_KEY','VERTEX_AI_PROJECT','VERTEX_AI_LOCATION','OPENAI_API_KEY'):
        os.environ.pop(key,None)
    attempts=[]
    def blocked(*args,**kwargs):
        attempts.append('network socket attempted');raise RuntimeError('Network access is disabled during the offline installation test')
    socket.create_connection=blocked;socket.socket.connect=blocked;socket.socket.connect_ex=blocked
    CHECKS.mkdir(parents=True,exist_ok=True)
    def run(command,cwd=None):
        r=subprocess.run(command,cwd=cwd or ROOT,check=True,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=120)
        return r.stdout
    pip_check=run([sys.executable,'-m','pip','check']).strip()
    freeze=run([sys.executable,'-m','pip','freeze'])
    (PACKAGE/'requirements.lock.txt').write_text(freeze,encoding='utf-8')
    sys.path.insert(0,str(VENDOR));sys.path.insert(0,str(PACKAGE/'adapters'))
    captured=io.StringIO();modules=[]
    with contextlib.redirect_stdout(captured),contextlib.redirect_stderr(captured):
        if cfg['provider']=='codex':
            from codex_backend import install
            install(CHECKS/'codex_offline',cfg['codex'])
        for name in ('google.genai','joblib','json_repair','matplotlib','numpy','cv2','pydantic','pymupdf','pymupdf4llm',
                     'OpenSSL','pypdf','dotenv','requests','rich','streamlit','thefuzz','tqdm',
                     'utils.gemini_utils','utils.openai_utils','utils.scholar_utils','methods.paper_writer'):
            importlib.import_module(name);modules.append(name)
    assert not attempts
    scholar=(VENDOR/'utils/scholar_utils.py').read_text(encoding='utf-8')
    assert 'print(f"Using S2 API Key: {S2_API_KEY}")' not in scholar
    help_text=run([sys.executable,'-X','utf8','-B',str(VENDOR/'paper_writing_cli.py'),'--help'],VENDOR)
    for flag in ('--raw_materials_dir','--latex_template_dir','--use_plotting'):assert flag in help_text
    from methods.agents.section_writing_agent import SectionWritingAgent
    figures=json.loads((PACKAGE/'trap_materials/figures/info.json').read_text(encoding='utf-8'))
    agent=SectionWritingAgent.__new__(SectionWritingAgent)
    figure_context=agent._format_figures_context(figures)
    assert all(f['name'] in figure_context and f['caption'] in figure_context for f in figures)
    from utils.pdf_utils import compile_latex,load_paper,pdf_to_grid_images
    latex=CHECKS/'latex';latex.mkdir(exist_ok=True);(latex/'figures').mkdir(exist_ok=True)
    source=(PACKAGE/'preview/pre_layout_check.tex').read_text(encoding='utf-8')
    source=source.replace(r'\graphicspath{{../trap_materials/figures/}}',r'\graphicspath{{figures/}}')
    (latex/'smoke.tex').write_text(source,encoding='utf-8')
    shutil.copyfile(PACKAGE/'templates/pre/references.bib',latex/'references.bib')
    for name in ('01_geometry.pdf','02_acceptance_harmonics.png'):shutil.copyfile(PACKAGE/'trap_materials/figures'/name,latex/'figures'/name)
    with contextlib.redirect_stdout(captured),contextlib.redirect_stderr(captured):
        compile_latex(str(latex),str(latex/'smoke_final.pdf'),'smoke',timeout=60)
    pdf=latex/'smoke_final.pdf';assert pdf.is_file(),'Upstream LaTeX compiler failed'
    log=(latex/'smoke.log').read_text(encoding='utf-8',errors='replace')
    assert 'There were undefined' not in log and r'Overfull \hbox' not in log
    text=load_paper(str(pdf));assert '1775/2048' in text and '013820' in text
    with contextlib.redirect_stdout(captured),contextlib.redirect_stderr(captured):
        grids=pdf_to_grid_images(str(pdf),str(CHECKS/'rendered'),scale=1.)
    assert grids and all(Path(x).is_file() and Path(x).stat().st_size>0 for x in grids),'Upstream page-image export failed'
    from pypdf import PdfReader
    pages=len(PdfReader(pdf).pages);assert pages==2
    from PIL import Image
    for grid in grids:
        with Image.open(grid) as im:im.verify()
    commit=run(['git','-C',str(VENDOR),'rev-parse','HEAD']).strip()
    codex=None;probe=None;probe_current=False;tests=None
    if cfg['provider']=='codex':
        executable=shutil.which('codex');assert executable,'Codex CLI not found'
        from codex_backend import model_environment
        auth=subprocess.run([executable,'login','status'],capture_output=True,text=True,encoding='utf-8',errors='replace',
                            env=model_environment(),timeout=30)
        codex=dict(installed=True,version=run([executable,'--version']).strip(),
                   auth='chatgpt' if auth.returncode==0 and 'ChatGPT' in auth.stdout+auth.stderr else 'not_chatgpt')
        test_run=subprocess.run([sys.executable,'-X','utf8','-B','-m','unittest','discover','-s','tests',
                                 '-p','test_paper_orchestra_codex.py','-v'],cwd=ROOT,capture_output=True,text=True,
                                encoding='utf-8',errors='replace',timeout=120)
        (CHECKS/'adapter_tests.txt').write_text(test_run.stdout+test_run.stderr,encoding='utf-8')
        assert test_run.returncode==0,'Codex adapter offline tests failed; see adapter_tests.txt'
        tests=dict(passed=True,log='paper_orchestra/.runtime/smoke_checks/adapter_tests.txt',model_calls=0)
        probe_path=PACKAGE/'codex_probe_status.json'
        if probe_path.is_file():
            probe=json.loads(probe_path.read_text(encoding='utf-8'))
            probe_current=bool(probe.get('passed') and
                probe.get('adapter_sha256')==sha(PACKAGE/'adapters/codex_backend.py') and
                probe.get('metadata_adapter_sha256')==sha(PACKAGE/'adapters/metadata_lookup.py') and
                probe.get('entrypoint_sha256')==sha(ROOT/'scripts/paper_orchestra_codex_entry.py'))
    continuation_verified=False
    generation=PACKAGE/'generation_status.json'
    if generation.is_file():
        g=json.loads(generation.read_text(encoding='utf-8'))
        continuation_verified=bool(g.get('curated_continuation_completed') and g.get('mechanical_checks_passed') and
            g.get('visual_review_passed') and g.get('writer_adapter_sha256')==sha(PACKAGE/'adapters/codex_backend.py') and
            g.get('final_source_sha256')==sha(ROOT/g['final_source']) and g.get('final_pdf_sha256')==sha(ROOT/g['final_pdf']))
    readiness=('manuscript_draft_generated_and_checked' if continuation_verified else
               'codex_ready_for_manuscript_run' if codex and codex['auth']=='chatgpt' and probe_current else
               'codex_installed_probe_or_login_required' if codex else 'installed_waiting_for_key')
    distributions={d.metadata['Name']:d.version for d in metadata.distributions()}
    result=dict(offline_checks_passed=True,readiness=readiness,provider=cfg['provider'],python=platform.python_version(),
         executable=sys.executable,virtual_environment=sys.prefix,system_site_packages=False,upstream_repository='https://github.com/google-research/paper-orchestra',
         upstream_commit=commit,upstream_requirements_sha256=sha(VENDOR/'requirements.txt'),requirements_lock_sha256=sha(PACKAGE/'requirements.lock.txt'),
         installed_distributions=distributions,imported_modules=modules,pip_check=pip_check,CLI_help=True,figure_input_compatibility=True,
         LaTeX_compile=True,PDF_text_extraction=True,PDF_pages=pages,PDF_image_export=True,network_attempts=len(attempts),model_API_calls=0,
         credential_configured=configured,credential_validity_tested=False,model_access_tested=False,
         model_API_key_required=cfg['provider']!='codex',codex=codex,adapter_tests=tests,
         separately_recorded_live_probe_current=probe_current,full_manuscript_run_tested=False,
         separately_recorded_curated_manuscript_verified=continuation_verified,stock_full_pipeline_completed=False,
         local_patches=['patches/hide_scholar_key.patch','patches/unicode_pdf_images.patch','patches/metadata_only_references.patch'],
         patched_scholar_source_sha256=sha(VENDOR/'utils/scholar_utils.py'),patched_pdf_utils_sha256=sha(VENDOR/'utils/pdf_utils.py'),
         patched_literature_agent_sha256=sha(VENDOR/'methods/agents/literature_review_agent.py'),
         smoke_pdf_path=pdf.relative_to(ROOT).as_posix(),smoke_pdf_sha256=sha(pdf),
         smoke_render_paths=[Path(x).relative_to(ROOT).as_posix() for x in grids],
         smoke_log_sha256=sha(latex/'smoke.log'),check_script_sha256=sha(Path(__file__)))
    write(PACKAGE/'setup_status.json',result)
    write(CHECKS/'import_log.json',dict(text=captured.getvalue(),network_attempts=attempts))
    print(json.dumps({k:v for k,v in result.items() if k not in ('installed_distributions','imported_modules','credential_configured')},indent=2,ensure_ascii=False))

if __name__=='__main__':main()
