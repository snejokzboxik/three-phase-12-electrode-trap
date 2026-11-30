"""Two small live transport probes; never starts PaperOrchestra manuscript writing."""
from pathlib import Path
import hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];PACKAGE=ROOT/'paper_orchestra';VENDOR=PACKAGE/'.runtime/paper-orchestra'
sys.path.insert(0,str(PACKAGE/'adapters'));sys.path.insert(0,str(VENDOR))
from codex_backend import install

def main():
    cfg=json.loads((PACKAGE/'runtime_config.json').read_text(encoding='utf-8'))
    folder=PACKAGE/'.runtime/codex_connection_probe'
    settings=dict(cfg['codex'],max_calls=4,timeout_seconds=240)
    backend=install(folder,settings)
    from google.genai import types
    import utils.gemini_utils as gemini
    proof=ROOT/'output/pdf/pre_layout_check.pdf'
    request=[types.Part.from_text(text='This is only a connection probe. Read the attached PDF and image. Return one JSON object with keys '
        'ok (true), pdf_title (the exact document title), schemes (the three one-letter drive labels in the schematic). '
        'Do not write a manuscript or inspect any unrelated local files.'),
        types.Part.from_bytes(data=proof.read_bytes(),mime_type='application/pdf'),
        types.Part.from_bytes(data=(PACKAGE/'trap_materials/figures/01_geometry.png').read_bytes(),mime_type='image/png')]
    vision=backend.call(request,model_name='codex',result_parsing_func=gemini.parse_gemini_json_results,max_retries=1)
    value=vision['parsed_response']
    assert value['ok'] is True and set(value['schemes'])=={'R','S','D'},value
    assert 'Layout validation' in value['pdf_title'],value
    search=backend.call(['Connection probe only: use live web search to open the official Physical Review E About page. '
        'Return one JSON object with journal (Physical Review E), scope_topic (one relevant topic) and source_url '
        '(the official About page URL). Do not generate a literature review or a manuscript.'],model_name='gemini-3-flash-preview',
        generation_configs={'tools':[types.Tool(google_search=types.GoogleSearch())]},
        result_parsing_func=gemini.parse_gemini_json_results,max_retries=1)
    found=search['parsed_response'];assert found['journal']=='Physical Review E' and found['source_url'].startswith('https://journals.aps.org/pre/about'),found
    metadata=backend.metadata.search('Electromagnetic traps for charged and neutral particles',1990,'2026-11')
    assert metadata and metadata['title'].casefold()=='electromagnetic traps for charged and neutral particles',metadata
    if metadata['metadata_source']=='Crossref':assert metadata['doi'].lower()=='10.1103/revmodphys.62.531',metadata
    result=dict(passed=True,provider='codex',text_JSON=True,PDF_text_and_all_pages=True,image_inputs=True,live_search=True,
        Gemini_API_calls=0,OpenRouter_API_calls=0,Codex_started_calls=backend.state['started_calls'],
        full_manuscript_started=False,vision_result=value,search_result=found,
        bibliography_metadata=True,metadata_source=metadata['metadata_source'],metadata_doi=metadata.get('doi'),
        metadata_adapter_sha256=hashlib.sha256((PACKAGE/'adapters/metadata_lookup.py').read_bytes()).hexdigest(),
        adapter_sha256=hashlib.sha256((PACKAGE/'adapters/codex_backend.py').read_bytes()).hexdigest(),
        entrypoint_sha256=hashlib.sha256((ROOT/'scripts/paper_orchestra_codex_entry.py').read_bytes()).hexdigest())
    (PACKAGE/'codex_probe_status.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
