"""Offline contract tests for the CLI transport and upstream parser integration."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import io,json,subprocess,sys,threading,time,unittest,uuid

ROOT=Path(__file__).resolve().parents[1];PACKAGE=ROOT/'paper_orchestra'
sys.path.insert(0,str(PACKAGE/'adapters'));sys.path.insert(0,str(PACKAGE/'.runtime/paper-orchestra'))
from codex_backend import CodexBackend,CodexBackendError,CodexUsageLimitError,pack_contents,has_search,search_evidence,install
from metadata_lookup import MetadataLookup,eligible

class FakeCLI:
    def __init__(self,responses=None,code=0,search_evidence=True):
        self.responses=list(responses or ['{"ok":true}']);self.calls=[];self.code=code;self.search_evidence=search_evidence
    def __call__(self,command,**kwargs):
        self.calls.append((command,kwargs));output=Path(command[command.index('--output-last-message')+1])
        if self.code==0:output.write_text(self.responses[min(len(self.calls)-1,len(self.responses)-1)],encoding='utf-8')
        events=[]
        if 'web_search="live"' in command and self.search_evidence:events.append({'type':'item.completed','item':{'type':'web_search','query':'test'}})
        events.append({'type':'turn.completed','usage':{'input_tokens':10,'output_tokens':5}})
        return subprocess.CompletedProcess(command,self.code,'\n'.join(json.dumps(e) for e in events),'')

class BackendTests(unittest.TestCase):
    def setUp(self):
        self.folder=PACKAGE/'.runtime/adapter_tests'/uuid.uuid4().hex;self.folder.mkdir(parents=True)
    def backend(self,fake=None,**settings):
        return CodexBackend(self.folder,dict(executable='fake-codex',**settings),runner=fake or FakeCLI())
    def test_json_return_cache_and_cli_contract(self):
        fake=FakeCLI();b=self.backend(fake)
        value=b.call(['Reply JSON'],result_parsing_func=json.loads)
        resumed=self.backend(fake)
        self.assertTrue(value['parsed_response']['ok']);self.assertEqual(resumed.call(['Reply JSON'],result_parsing_func=json.loads),value)
        self.assertEqual(len(fake.calls),1);self.assertEqual(resumed.state['cache_hits'],1)
        command,options=fake.calls[0]
        self.assertIn('read-only',command);self.assertIn('--ephemeral',command)
        self.assertIn('web_search="disabled"',command);self.assertEqual(options['input'].count('Reply JSON'),1)
    def test_search_required_and_missing_search_event_is_rejected(self):
        b=self.backend(FakeCLI(search_evidence=False))
        with self.assertRaisesRegex(CodexBackendError,'no web-search event'):
            b.call('search',generation_configs={'tools':[{'google_search':{}}]},result_parsing_func=json.loads)
        self.assertEqual(b.state['completed_calls'],0)
    def test_search_mapping_and_system_instruction(self):
        fake=FakeCLI();b=self.backend(fake)
        result=b.call('find a paper',generation_configs={'tools':[{'google_search':{}}],'system_instruction':'Keep exact results'},result_parsing_func=json.loads)
        self.assertTrue(result['parsed_response']['ok']);self.assertIn('web_search="live"',fake.calls[0][0])
        self.assertIn('Keep exact results',fake.calls[0][1]['input'])
    def test_official_apps_search_events_are_valid_evidence(self):
        event={'type':'item.completed','item':{'type':'mcp_tool_call','server':'codex_apps',
            'tool':'search_service.web_run','status':'completed','arguments':{'system2_search_query':[{'q':'paper title'}]}}}
        self.assertEqual(search_evidence([event]),[event])
        event['item']['status']='failed';self.assertFalse(search_evidence([event]))
    def test_model_text_mentioning_search_is_not_evidence(self):
        self.assertFalse(search_evidence([{'type':'item.completed','item':{'type':'agent_message','text':'I used web_search'}}]))
    def test_no_direct_provider_credentials_in_child(self):
        fake=FakeCLI();b=self.backend(fake)
        with patch.dict('os.environ',{'GEMINI_API_KEY':'dummy','OPENAI_API_KEY':'dummy','CODEX_API_KEY':'dummy'}):b.call('x')
        env=fake.calls[0][1]['env']
        self.assertNotIn('GEMINI_API_KEY',env);self.assertNotIn('OPENAI_API_KEY',env);self.assertNotIn('CODEX_API_KEY',env)
    def test_malformed_answer_retry_is_bounded(self):
        fake=FakeCLI(['not JSON','{"ok":true}']);b=self.backend(fake,parse_attempts=2)
        self.assertTrue(b.call('x',result_parsing_func=json.loads)['parsed_response']['ok']);self.assertEqual(len(fake.calls),2)
        b=self.backend(FakeCLI(['not JSON']),parse_attempts=1)
        with self.assertRaisesRegex(CodexBackendError,'failed the upstream parser'):b.call('different',result_parsing_func=json.loads)
    def test_transport_errors_do_not_retry(self):
        fake=FakeCLI(code=1);b=self.backend(fake)
        with self.assertRaises(CodexBackendError):b.call('x',max_retries=5)
        self.assertEqual(len(fake.calls),1)
    def test_account_limit_stops_new_calls_and_survives_restart(self):
        calls=[]
        def exhausted(command,**kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(command,1,json.dumps({'type':'error','message':'You have hit your usage limit.'}),'')
        b=self.backend(exhausted)
        with self.assertRaises(CodexUsageLimitError):b.call('first')
        with self.assertRaises(CodexUsageLimitError):b.call('second')
        resumed=self.backend(exhausted)
        with self.assertRaises(CodexUsageLimitError):resumed.call('third')
        self.assertEqual(len(calls),1);self.assertEqual(resumed.state['started_calls'],1)
    def test_limit_prevents_another_process(self):
        fake=FakeCLI();b=self.backend(fake,max_calls=1);b.call('first')
        with self.assertRaisesRegex(CodexBackendError,'call limit'):b.call('second')
        self.assertEqual(len(fake.calls),1)
    def test_repeated_reviews_are_distinct_and_resume_replays_each_occurrence(self):
        fake=FakeCLI();b=self.backend(fake)
        with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(lambda _:b.call('same'),range(2)))
        self.assertEqual(len(fake.calls),2)
        self.assertNotEqual(fake.calls[0][0][-2],fake.calls[1][0][-2])
        resumed=self.backend(fake)
        self.assertEqual(resumed.call('same'),results[0]);self.assertEqual(resumed.call('same'),results[1])
        self.assertEqual(len(fake.calls),2)
    def test_parallel_calls_keep_an_exact_global_limit(self):
        fake=FakeCLI();active=0;peak=0;guard=threading.Lock()
        def runner(*args,**kwargs):
            nonlocal active,peak
            with guard:active+=1;peak=max(peak,active)
            try:time.sleep(.05);return fake(*args,**kwargs)
            finally:
                with guard:active-=1
        b=CodexBackend(self.folder,{'executable':'fake-codex','max_calls':3},runner=runner)
        def call(i):
            try:b.call(str(i));return True
            except CodexBackendError:return False
        with ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(call,range(6)))
        self.assertEqual(sum(results),3);self.assertEqual(b.state['started_calls'],3)
        self.assertEqual(b.state['completed_calls'],3);self.assertGreaterEqual(peak,2)
        self.assertEqual(json.loads(b.state_path.read_text())['started_calls'],3)
    def test_explicit_compatible_transport_cache_is_reparsed(self):
        fake=FakeCLI();old_sha='0'*64
        with patch('codex_backend.sha',return_value=old_sha):
            old=self.backend(fake);old.call('same request',result_parsing_func=json.loads)
        new=CodexBackend(self.folder,{'executable':'fake-codex'},runner=fake,compatible_adapter_hashes=[old_sha])
        self.assertTrue(new.call('same request',result_parsing_func=json.loads)['parsed_response']['ok'])
        self.assertEqual(len(fake.calls),1);self.assertEqual(new.state['cache_hits'],1)
    def test_completed_search_rejected_by_old_detector_is_recovered(self):
        fake=FakeCLI();old_sha='0'*64;settings={'executable':'fake-codex','max_calls':1}
        with patch('codex_backend.sha',return_value=old_sha),patch('codex_backend.search_evidence',return_value=[]):
            old=CodexBackend(self.folder,settings,runner=fake)
            with self.assertRaisesRegex(CodexBackendError,'no web-search event'):
                old.call('search',generation_configs={'tools':[{'google_search':{}}]},result_parsing_func=json.loads)
        new=CodexBackend(self.folder,settings,runner=fake,compatible_adapter_hashes=[old_sha])
        value=new.call('search',generation_configs={'tools':[{'google_search':{}}]},result_parsing_func=json.loads)
        self.assertTrue(value['parsed_response']['ok']);self.assertEqual(len(fake.calls),1)
        self.assertEqual(new.state['completed_calls'],1);self.assertEqual(new.state['started_calls'],1)
    def test_inline_image_and_pdf_preserve_every_page(self):
        import pymupdf
        from PIL import Image
        from google.genai import types
        doc=pymupdf.open()
        for word in ('first page','second page'):doc.new_page().insert_text((30,40),word)
        stream=io.BytesIO();Image.new('RGB',(30,20),'red').save(stream,format='PNG')
        content=types.Content(parts=[types.Part.from_text(text='Header'),types.Part.from_bytes(data=doc.tobytes(),mime_type='application/pdf'),
                                    types.Part.from_bytes(data=stream.getvalue(),mime_type='image/png')])
        text,images,files=pack_contents(content,self.folder/'inputs')
        self.assertIn('first page',text);self.assertIn('second page',text);self.assertEqual(len(images),3)
        self.assertTrue(all(p.is_file() for p in images));self.assertEqual(files[0]['pages'],2)
        with self.assertRaisesRegex(CodexBackendError,'no pages were silently dropped'):pack_contents(content,self.folder/'too_many',max_pdf_pages=1)
    def test_unknown_tools_and_blobs_fail_explicitly(self):
        with self.assertRaises(CodexBackendError):has_search({'tools':[{'function_declarations':[{}]}]})
        with self.assertRaises(CodexBackendError):pack_contents({'inline_data':{'data':b'x','mime_type':'audio/wav'}},self.folder/'unsupported')
    def test_installed_upstream_wrappers_and_generic_routes(self):
        b=install(self.folder,{'executable':'fake-codex'});fake=FakeCLI();b.runner=fake
        import utils.gemini_utils as g
        import utils.openai_utils as o
        import utils.llm_backend_utils as generic
        self.assertTrue(g.call_gemini_with_text_prompt('text','codex')['parsed_response']['ok'])
        self.assertTrue(generic.call_llm_with_text_prompt('generic','gpt-named-alias')['parsed_response']['ok'])
        with self.assertRaises(CodexBackendError):g.get_genai_client()
        with self.assertRaises(CodexBackendError):o.get_openai_client()
        with self.assertRaises(CodexBackendError):g.generate_image_with_gemini('codex','image')
        from methods.agents.outline_agent import OutlineAgent
        self.assertEqual(OutlineAgent.run.__globals__['call_gemini_with_contents'].keywords['result_parsing_func'],g.parse_gemini_json_results)
    def test_actual_outline_agent_uses_default_json_parser(self):
        b=install(self.folder,{'executable':'fake-codex'});b.runner=FakeCLI()
        from methods.agents.outline_agent import OutlineAgent
        import utils.gemini_utils as g
        # A previously imported agent holds the earlier wrapper; install its
        # current transport explicitly, as a fresh entrypoint import does.
        with patch.dict(OutlineAgent.run.__globals__,call_gemini_with_contents=g.call_gemini_with_contents):
            source=self.folder/'context.md';source.write_text('Supplied context',encoding='utf-8')
            target=self.folder/'outline.json'
            result=OutlineAgent().run(str(source),str(source),str(source),str(source),str(target))
        self.assertIsInstance(result,dict);self.assertTrue(json.loads(target.read_text())['ok'])
    def test_upstream_latex_and_json_latex_parsers(self):
        import utils.gemini_utils as g
        fake=FakeCLI(['```latex\n\\documentclass{article}\n```',
                      '```json\n{"edited":true}\n```\n```latex\n\\begin{document}ok\\end{document}\n```'])
        b=self.backend(fake)
        result=b.call('latex',result_parsing_func=g.parse_gemini_latex_results)
        self.assertIn(r'\documentclass',result['parsed_response'])
        mixed=b.call('mixed',result_parsing_func=g.parse_gemini_json_latex_response)
        self.assertTrue(json.loads(mixed['parsed_response'])['json']['edited'])

class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.folder=PACKAGE/'.runtime/adapter_tests'/uuid.uuid4().hex;self.folder.mkdir(parents=True)
        self.item={'title':['Exact paper title'],'DOI':'10.1234/example','published':{'date-parts':[[1990,7,1]]},
                   'author':[{'given':'A','family':'Author'}],'container-title':['Journal'],'volume':'62','page':'531'}
    def response(self,items):
        class Response:
            status_code=200
            def json(self):return {'message':{'items':items}}
        return Response()
    def test_crossref_fallback_empty_abstract_and_cache(self):
        calls=[]
        def get(*args,**kwargs):calls.append(args);return self.response([self.item])
        lookup=MetadataLookup(self.folder,lambda *a:None,get)
        result=lookup.search('Exact paper title',1990,'2026-11')
        self.assertEqual(result['doi'],'10.1234/example');self.assertEqual(result['abstract'],'')
        self.assertIsNone(result['citationCount']);self.assertEqual(result['metadata_source'],'Crossref')
        self.assertEqual(lookup.search('Exact paper title',1990,'2026-11'),result);self.assertEqual(len(calls),1)
    def test_ambiguous_titles_and_wrong_year_are_rejected(self):
        other=dict(self.item,DOI='10.1234/another')
        lookup=MetadataLookup(self.folder,lambda *a:None,lambda *a,**k:self.response([self.item,other]))
        self.assertIsNone(lookup.search('Exact paper title',1990))
        self.assertIsNone(lookup.search('Exact paper title',1991))
    def test_cutoff_and_incomplete_dates_are_conservative(self):
        item=dict(title='Exact paper title',year=1990,publicationDate='1990-07-01')
        self.assertFalse(eligible(item,item['title'],1990,'1990-07'))
        self.assertTrue(eligible(item,item['title'],1990,'1990-08'))
        item['publicationDate']='1990'
        self.assertFalse(eligible(item,item['title'],1990,'1990-12'))
        self.assertTrue(eligible(item,item['title'],1990,'1991-01'))
    def test_temporary_failure_does_not_poison_cache(self):
        calls=[]
        class Failure:status_code=429
        def get(*args,**kwargs):calls.append(args);return Failure() if len(calls)==1 else self.response([self.item])
        lookup=MetadataLookup(self.folder,lambda *a:None,get)
        self.assertIsNone(lookup.search('Exact paper title',1990))
        self.assertIsNotNone(lookup.search('Exact paper title',1990));self.assertEqual(len(calls),2)
    def test_verified_metadata_without_abstract_survives_upstream(self):
        from methods.agents.literature_review_agent import HybridLiteratureAgent
        agent=HybridLiteratureAgent.__new__(HybridLiteratureAgent);agent.registry_lock=__import__('threading').Lock()
        candidate={'title':'Exact paper title','year':1990,'reason':'Check related work'}
        lookup=MetadataLookup(self.folder,lambda *a:None,lambda *a,**k:self.response([self.item]))
        registry={}
        with patch.dict(HybridLiteratureAgent._enrich_and_register_paper.__globals__,s2_title_search=lookup.search):
            agent._enrich_and_register_paper(candidate,{'section':'Introduction'},registry,'2026-11')
        self.assertEqual(len(registry),1)
        papers=list(registry.values());bib=agent._generate_bibtex(papers);mapping=agent._generate_citation_map(papers)
        self.assertIn('doi={10.1234/example}',bib)
        self.assertIn('metadata_only',next(iter(mapping.values()))['content_evidence'])

if __name__=='__main__':unittest.main()
