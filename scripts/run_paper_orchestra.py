"""Local PaperOrchestra launcher. Default is an offline configuration preview."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import argparse,json,os,re,subprocess,sys

ROOT=Path(__file__).resolve().parents[1];PACKAGE=ROOT/'paper_orchestra'
VENDOR=PACKAGE/'.runtime/paper-orchestra'
PYTHON=PACKAGE/'.venv/Scripts/python.exe'
ENV_KEYS=('GEMINI_API_KEY','SEMANTIC_SCHOLAR_API_KEY','VERTEX_AI_PROJECT','VERTEX_AI_LOCATION')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--check',action='store_true',help='Run offline dependency and TeX checks')
    mode.add_argument('--run',action='store_true',help='Run manuscript generation using the configured backend')
    mode.add_argument('--probe',action='store_true',help='Run short Codex text/vision/search connection probes, not a manuscript')
    p.add_argument('--draft-name',help='New output-directory name; existing directories are never reused')
    p.add_argument('--reuse-cache-from',help='Copy successful model cache and its spent-call counter from an interrupted draft into a NEW draft')
    args=p.parse_args()
    if args.reuse_cache_from and not args.run:p.exit(2,'--reuse-cache-from requires --run.\n')
    if not PYTHON.is_file() or not (VENDOR/'paper_writing_cli.py').is_file():
        p.exit(2,'PaperOrchestra runtime is not installed. See paper_orchestra/INSTALLATION_RU.md.\n')
    env=os.environ.copy();env['PYTHONUTF8']='1';env['PYTHONIOENCODING']='utf-8';env['PYTHONDONTWRITEBYTECODE']='1'
    if args.check:
        return subprocess.call([str(PYTHON),'-X','utf8','-B',str(ROOT/'scripts/check_paper_orchestra_runtime.py')],cwd=ROOT,env=env)
    if args.probe:
        return subprocess.call([str(PYTHON),'-X','utf8','-B',str(ROOT/'scripts/probe_paper_orchestra_codex.py')],cwd=ROOT,env=env)
    from dotenv import dotenv_values
    local=dotenv_values(PACKAGE/'.env')
    # Explicit local values, including blanks, select this project's backend.
    for key in ENV_KEYS:
        if key in local:env[key]=local[key] or ''
    cfg=json.loads((PACKAGE/'runtime_config.json').read_text(encoding='utf-8'))
    if cfg['provider'] not in ('gemini','codex'):p.exit(2,'Unsupported configured provider.\n')
    if cfg['use_plotting'] is not False:p.exit(2,'Prepared research figures require use_plotting=false.\n')
    timestamp=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=3))).strftime('%Y%m%d_%H%M%S')
    name=args.draft_name or f'draft_{timestamp}'
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',name):p.exit(2,'Use an ASCII draft name containing letters, numbers, underscore or hyphen.\n')
    output=PACKAGE/'drafts'/name
    if output.exists():p.exit(2,'This draft directory already exists. Choose a new --draft-name.\n')
    raw=PACKAGE/'trap_materials';template=PACKAGE/'templates/pre'
    for path in (raw/cfg['idea_filename'],raw/cfg['experimental_log_filename'],raw/'figures/info.json',template/'template.tex',template/'guidelines.md'):
        if not path.is_file():p.exit(2,f'Missing input file: {path.name}\n')
    entry=ROOT/'scripts/paper_orchestra_codex_entry.py' if cfg['provider']=='codex' else VENDOR/'paper_writing_cli.py'
    command=[str(PYTHON),'-X','utf8','-B',str(entry),
        '--raw_materials_dir',str(raw),'--latex_template_dir',str(template),'--output_dir',str(output),
        '--idea_filename',cfg['idea_filename'],'--experimental_log_filename',cfg['experimental_log_filename'],
        '--writer_model_name',cfg['writer_model_name'],'--reflection_model_name',cfg['reflection_model_name'],'--use_plotting','false']
    if cfg.get('research_cutoff'):command+=['--research_cutoff',cfg['research_cutoff']]
    key_present=bool(env.get('GEMINI_API_KEY'))
    vertex_present=bool(env.get('VERTEX_AI_PROJECT') and env.get('VERTEX_AI_LOCATION'))
    auth=None
    if cfg['provider']=='codex':
        import shutil
        executable=shutil.which('codex')
        if not executable:p.exit(2,'Codex CLI is not installed.\n')
        for key in (*ENV_KEYS,'GOOGLE_API_KEY','OPENAI_API_KEY','CODEX_API_KEY'):
            if key!='SEMANTIC_SCHOLAR_API_KEY':env.pop(key,None)
        status=subprocess.run([executable,'login','status'],capture_output=True,text=True,encoding='utf-8',errors='replace',env=env)
        auth='chatgpt' if status.returncode==0 and 'ChatGPT' in status.stdout+status.stderr else 'not_chatgpt'
        env['PAPER_ORCHESTRA_CALLS_DIR']=str(output/'codex_calls')
    if not args.run:
        print(json.dumps(dict(mode='preview_only',provider=cfg['provider'],codex_auth=auth,python=str(PYTHON),writer_model=cfg['writer_model_name'],
              reflection_model=cfg['reflection_model_name'],raw_materials=str(raw),template=str(template),output=str(output),
              key_configured=key_present,vertex_configured=vertex_present,semantic_scholar_key_configured=bool(env.get('SEMANTIC_SCHOLAR_API_KEY')),
              model_access_tested=False,API_calls=0,command=command),indent=2,ensure_ascii=False))
        return 0
    if cfg['provider']=='codex' and auth!='chatgpt':p.exit(2,'Sign in through codex login with ChatGPT before running this backend. No generation was started.\n')
    if cfg['provider']=='gemini' and not (key_present or vertex_present):p.exit(2,'Add GEMINI_API_KEY to paper_orchestra/.env before --run. No API request was made.\n')
    if args.reuse_cache_from:
        import shutil
        if cfg['provider']!='codex' or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',args.reuse_cache_from):p.exit(2,'Choose an existing Codex draft using an ASCII name.\n')
        previous=PACKAGE/'drafts'/args.reuse_cache_from
        if not (previous/'codex_calls/state.json').is_file():p.exit(2,'The source draft has no model-call state.\n')
        # Preserve the original run in full; only copy its transport cache. A
        # complete restart replays exact requests and keeps the spent-call cap.
        output.mkdir(parents=True)
        shutil.copytree(previous/'codex_calls',output/'codex_calls')
        (output/'cache_reuse.json').write_text(json.dumps(dict(source_draft=args.reuse_cache_from,
            copied_counter=json.loads((output/'codex_calls/state.json').read_text(encoding='utf-8')),
            restart_mode='new_output_directory; exact matching cached replies only'),indent=2)+'\n',encoding='utf-8')
    code=subprocess.call(command,cwd=VENDOR,env=env)
    if code:return code
    if not (output/'final_paper.pdf').is_file() or not (output/'content_refinement_workdir/final_refined_paper.tex').is_file():
        p.exit(1,'The upstream command ended without a final PDF; check the draft logs.\n')
    print(f'Completed manuscript draft: {output / "final_paper.pdf"}')
    return 0

if __name__=='__main__':sys.exit(main())
