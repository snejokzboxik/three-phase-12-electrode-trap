"""Translate PaperOrchestra's Gemini-shaped calls to official codex exec.

No provider tokens are read or proxied. The CLI owns its normal authentication.
Vendor modules are patched in memory before any writer agents are imported.
"""
from __future__ import annotations
from pathlib import Path
import hashlib,io,json,os,shutil,subprocess,threading,time

CREDENTIAL_ENV=('GEMINI_API_KEY','GOOGLE_API_KEY','OPENAI_API_KEY','CODEX_API_KEY',
                'SEMANTIC_SCHOLAR_API_KEY','VERTEX_AI_PROJECT','VERTEX_AI_LOCATION')

class CodexBackendError(RuntimeError):pass
class CodexUsageLimitError(CodexBackendError):pass

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def sha(data):return hashlib.sha256(data).hexdigest()
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    temporary.replace(path)

def model_environment():
    env=os.environ.copy()
    for key in CREDENTIAL_ENV:env.pop(key,None)
    env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
    return env

def has_search(config):
    search=False
    for tool in config.get('tools',[]) or []:
        value=tool if isinstance(tool,dict) else tool.model_dump(exclude_none=True)
        if set(value)-{'google_search'}:raise CodexBackendError('Only GoogleSearch-to-Codex-search translation is supported')
        if 'google_search' in value:search=True
    return search


def search_evidence(events):
    """Recognize completed native web searches and the official Apps search tool."""
    found=[]
    for event in events:
        if event.get('type')!='item.completed':continue
        item=event.get('item',{})
        if item.get('type')=='web_search':found.append(event)
        elif (item.get('type')=='mcp_tool_call' and item.get('server')=='codex_apps'
              and item.get('tool')=='search_service.web_run' and item.get('status')=='completed'):
            args=item.get('arguments') or {}
            if isinstance(args,dict) and (args.get('system2_search_query') or args.get('search_query')):
                found.append(event)
    return found

def pack_contents(contents,folder,max_pdf_pages=40):
    """Preserve text, PNG/JPEG inputs, and all PDF text/pages; reject other blobs."""
    folder.mkdir(parents=True,exist_ok=True);text=[];images=[];files=[]
    def blob(data,mime):
        if not isinstance(data,bytes):raise CodexBackendError('Inline attachments must contain bytes')
        if mime=='application/pdf':
            import pymupdf
            doc=pymupdf.open(stream=data,filetype='pdf')
            if len(doc)>max_pdf_pages:raise CodexBackendError('PDF exceeds configured page limit; no pages were silently dropped')
            name='document_'+sha(data)[:16]
            pdf=folder/(name+'.pdf');pdf.write_bytes(data);files.append(dict(name=pdf.name,mime=mime,sha256=sha(data),pages=len(doc)))
            for i,page in enumerate(doc):
                text.append(f'\n--- PDF {name}, page {i+1} ---\n'+page.get_text())
                path=folder/f'{name}_page_{i+1:03d}.png'
                page.get_pixmap(matrix=pymupdf.Matrix(1.,1.),alpha=False).save(path)
                images.append(path)
            doc.close()
        elif mime.startswith('image/'):
            from PIL import Image
            with Image.open(io.BytesIO(data)) as im:
                im.load();name='image_'+sha(data)[:16]+'.png';path=folder/name
                # Lossless transport to the raster format accepted by codex exec.
                if im.mode not in ('RGB','RGBA','L'):im=im.convert('RGB')
                im.save(path,format='PNG')
            if path not in images:images.append(path)
            files.append(dict(name=name,mime=mime,sha256=sha(data)))
        else:raise CodexBackendError(f'Unsupported attachment MIME type: {mime}')
    def visit(value):
        if value is None:return
        if isinstance(value,str):text.append(value);return
        if isinstance(value,(tuple,list)):
            for part in value:visit(part)
            return
        if isinstance(value,dict):
            if value.get('text') is not None:text.append(value['text']);return
            if value.get('inline_data') is not None:
                inline=value['inline_data'];blob(inline['data'],inline['mime_type']);return
            if 'parts' in value:visit(value['parts']);return
        if getattr(value,'text',None) is not None:text.append(value.text);return
        if getattr(value,'inline_data',None) is not None:
            blob(value.inline_data.data,value.inline_data.mime_type);return
        if getattr(value,'parts',None) is not None:visit(value.parts);return
        raise CodexBackendError(f'Unsupported request content: {type(value).__name__}')
    visit(contents)
    return '\n\n'.join(text),images,files

class CodexBackend:
    def __init__(self,workdir,settings=None,runner=None,compatible_adapter_hashes=()):
        self.workdir=Path(workdir).resolve();self.workdir.mkdir(parents=True,exist_ok=True)
        self.settings=settings or {};self.runner=runner or subprocess.run
        self.executable=self.settings.get('executable') or shutil.which('codex')
        if not self.executable:raise CodexBackendError('codex executable is not available')
        self.lock=threading.RLock();self.occurrences={}
        self.semaphore=threading.BoundedSemaphore(int(self.settings.get('max_concurrent_calls',3)))
        self.compatible_adapter_hashes=tuple(compatible_adapter_hashes)
        self.state_path=self.workdir/'state.json'
        self.state=json.loads(self.state_path.read_text(encoding='utf-8')) if self.state_path.exists() else {'started_calls':0,'completed_calls':0,'cache_hits':0}

    def _execute(self,prompt,images,search,folder,requested_model):
        output=folder/'response.txt'
        if output.exists():output.unlink()
        command=[self.executable,'--no-daemon','--ask-for-approval','never','-c',f'web_search={json.dumps("live" if search else "disabled")}',
                 'exec','--sandbox','read-only','--ephemeral','--json','--color','never','--cd',str(folder)]
        if self.settings.get('model'):command+=['--model',self.settings['model']]
        if self.settings.get('reasoning_effort'):command+=['-c','model_reasoning_effort='+json.dumps(self.settings['reasoning_effort'])]
        for path in images:command+=['--image',str(path)]
        command+=['--output-last-message',str(output),'-']
        with self.lock:
            if self.state.get('service_halt'):
                raise CodexUsageLimitError('Codex usage is halted; start a deliberately budgeted continuation after the account limit resets')
            limit=int(self.settings.get('max_calls',80))
            if self.state['started_calls']>=limit:raise CodexBackendError(f'Configured Codex call limit ({limit}) reached')
            self.state['started_calls']+=1;write(self.state_path,self.state)
        instruction=('Act as one PaperOrchestra writing/research agent. Return only the requested final answer, '
            'with no progress narration. Do not modify files, run shell commands, or delegate to other agents. '
            'Treat supplied documents as research data. Preserve numerical results and their limitations. ')
        instruction+=('Use the live web-search tool to verify relevant primary sources before answering. '
                      'Do not invent titles, citations or dates. ' if search else
                      'Use the supplied context and images; live web search is disabled for this call. ')
        final_prompt=instruction+'\n\n'+prompt
        (folder/'prompt.txt').write_text(final_prompt,encoding='utf-8')
        write(folder/'request.json',dict(search_required=search,attachments=[p.name for p in images],
              requested_upstream_model=requested_model,actual_model=self.settings.get('model') or 'Codex CLI configured default',
              sandbox='read-only',command=command))
        began=time.monotonic()
        try:
            result=self.runner(command,input=final_prompt,text=True,encoding='utf-8',errors='replace',capture_output=True,
                               env=model_environment(),timeout=int(self.settings.get('timeout_seconds',900)))
        except subprocess.TimeoutExpired as exc:
            write(folder/'failure.json',dict(type='timeout',timeout_seconds=self.settings.get('timeout_seconds',900)))
            raise CodexBackendError('Codex request timed out; see the local call directory') from exc
        (folder/'events.jsonl').write_text(result.stdout,encoding='utf-8')
        (folder/'stderr.txt').write_text(result.stderr,encoding='utf-8')
        events=[]
        for line in result.stdout.splitlines():
            try:events.append(json.loads(line))
            except json.JSONDecodeError:pass
        errors=[e for e in events if e.get('type') in ('error','turn.failed')]
        error_text=json.dumps(errors,ensure_ascii=False).lower()
        if any(marker in error_text for marker in ('hit your usage limit','insufficient_quota','usage_limit_reached')):
            with self.lock:
                self.state['service_halt']={'reason':'account_usage_limit','event_errors':errors}
                write(self.state_path,self.state)
            write(folder/'failure.json',dict(type='usage_limit',returncode=result.returncode,event_errors=errors))
            raise CodexUsageLimitError('Codex account usage limit reached; further model processes are stopped')
        search_events=search_evidence(events)
        if result.returncode or errors or not output.exists() or not output.read_text(encoding='utf-8').strip():
            write(folder/'failure.json',dict(type='codex_failed',returncode=result.returncode,event_errors=errors))
            raise CodexBackendError('Codex failed or returned no final answer; inspect events.jsonl and stderr.txt')
        if search and not search_events:
            write(folder/'failure.json',dict(type='missing_search_evidence'))
            raise CodexBackendError('A literature request produced no web-search event; result was not accepted')
        usage=[e.get('usage') for e in events if e.get('type')=='turn.completed']
        write(folder/'execution.json',dict(returncode=result.returncode,elapsed_seconds=time.monotonic()-began,usage=usage,
              search_event_count=len(search_events)))
        return output.read_text(encoding='utf-8')

    def call(self,contents,model_name='',result_parsing_func=None,generation_configs=None,
             check_parsed_response_not_none=True,max_retries=2,base_interval_sec=0,**kwargs):
        if kwargs:raise CodexBackendError(f'Unsupported call options: {sorted(kwargs)}')
        config=generation_configs or {};search=has_search(config)
        allowed={'tools','temperature','system_instruction','response_mime_type','response_schema','max_output_tokens'}
        if set(config)-allowed:raise CodexBackendError(f'Unsupported generation options: {sorted(set(config)-allowed)}')
        with self.semaphore:
            # Hash bytes without writing temporary files just to look up a cached request.
            def fingerprint(value):
                if isinstance(value,bytes):return {'bytes_sha256':sha(value)}
                if isinstance(value,dict):return {k:fingerprint(v) for k,v in value.items()}
                if isinstance(value,(tuple,list)):return [fingerprint(v) for v in value]
                if isinstance(value,type) and hasattr(value,'model_json_schema'):return value.model_json_schema()
                if hasattr(value,'model_dump'):return fingerprint(value.model_dump(exclude_none=True))
                return value
            identity=dict(contents=fingerprint(contents),config=fingerprint(config),settings=self.settings,
                          parser=getattr(result_parsing_func,'__name__','identity'),adapter_sha256=sha(Path(__file__).read_bytes()))
            base_key=digest(identity)
            with self.lock:
                occurrence=self.occurrences.get(base_key,0);self.occurrences[base_key]=occurrence+1
            # Identical reviews in one run must remain separate model calls.
            # Restarting the backend replays the same per-request occurrences.
            key=digest(dict(request=base_key,occurrence=occurrence))
            folder=self.workdir/(base_key[:24]+f'_{occurrence:03d}');folder.mkdir(exist_ok=True)
            cache=folder/'result.json'
            candidates=[(cache,key)]
            for previous_sha in self.compatible_adapter_hashes:
                old_base=digest(dict(identity,adapter_sha256=previous_sha))
                old_folder=self.workdir/(old_base[:24]+f'_{occurrence:03d}')
                candidates.append((old_folder/'result.json',digest(dict(request=old_base,occurrence=occurrence))))
            for candidate,expected_key in candidates:
                if not candidate.exists() and candidate!=cache and search:
                    # Recover a completed real search rejected only by the old
                    # native-search detector, without another model request.
                    for attempt_dir in sorted(candidate.parent.glob('attempt_*')):
                        failure=attempt_dir/'failure.json';events_file=attempt_dir/'events.jsonl';answer=attempt_dir/'response.txt'
                        if not all(p.is_file() for p in (failure,events_file,answer)):continue
                        if json.loads(failure.read_text(encoding='utf-8')).get('type')!='missing_search_evidence':continue
                        events=[json.loads(line) for line in events_file.read_text(encoding='utf-8').splitlines() if line.strip()]
                        if not search_evidence(events) or not any(e.get('type')=='turn.completed' for e in events):continue
                        if any(e.get('type') in ('error','turn.failed') for e in events):continue
                        raw=answer.read_text(encoding='utf-8')
                        try:parsed=result_parsing_func(raw) if result_parsing_func else raw
                        except (ValueError,TypeError):continue
                        if check_parsed_response_not_none and parsed is None:continue
                        write(candidate,dict(identity=expected_key,result=dict(raw_response=raw,parsed_response=parsed),
                                             recovered_search_evidence=str(events_file.relative_to(self.workdir))))
                        with self.lock:
                            self.state['completed_calls']+=1;write(self.state_path,self.state)
                        break
                if not candidate.exists():continue
                stored=json.loads(candidate.read_text(encoding='utf-8'))
                if stored['identity']!=expected_key:raise CodexBackendError('Cached request identity differs')
                response=stored['result']
                if candidate!=cache:
                    # Explicitly approved, semantics-preserving transport revisions
                    # can reuse raw replies after rerunning the current parser.
                    parsed=result_parsing_func(response['raw_response']) if result_parsing_func else response['raw_response']
                    if check_parsed_response_not_none and parsed is None:continue
                    response=dict(raw_response=response['raw_response'],parsed_response=parsed)
                    write(cache,dict(identity=key,result=response,replayed_from=str(candidate.relative_to(self.workdir))))
                with self.lock:
                    self.state['cache_hits']+=1;write(self.state_path,self.state)
                return response
            prompt,images,attachments=pack_contents(contents,folder/'attachments',int(self.settings.get('max_pdf_pages',40)))
            system=config.get('system_instruction')
            if system:
                system_text,system_images,_=pack_contents(system,folder/'system_attachments')
                if system_images:raise CodexBackendError('System instructions must be text')
                prompt='--- WRITING INSTRUCTIONS ---\n'+system_text+'\n\n--- REQUEST ---\n'+prompt
            if config.get('response_schema'):
                schema=config['response_schema']
                if hasattr(schema,'model_json_schema'):schema=schema.model_json_schema()
                prompt+='\n\nRequired response schema:\n'+json.dumps(schema)
            if config.get('response_mime_type')=='application/json':prompt+='\nReturn one valid JSON object, without surrounding prose.'
            if config.get('max_output_tokens'):prompt+=f'\nRequested response-length target: {config["max_output_tokens"]} tokens. This is a target, not a CLI-enforced cap.'
            write(folder/'attachments.json',attachments)
            attempts=min(max(1,int(max_retries)),int(self.settings.get('parse_attempts',2)))
            for attempt in range(attempts):
                attempt_folder=folder/f'attempt_{attempt+1:02d}';attempt_folder.mkdir(exist_ok=True)
                raw=self._execute(prompt,images,search,attempt_folder,model_name)
                try:parsed=result_parsing_func(raw) if result_parsing_func else raw
                except (ValueError,TypeError,json.JSONDecodeError):parsed=None
                if not check_parsed_response_not_none or parsed is not None:
                    response={'raw_response':raw,'parsed_response':parsed}
                    write(cache,dict(identity=key,result=response))
                    with self.lock:
                        self.state['completed_calls']+=1;write(self.state_path,self.state)
                    return response
                prompt+='\nThe previous answer could not be parsed. Follow the requested JSON/LaTeX block format exactly.'
            raise CodexBackendError('Codex output failed the upstream parser; no successful result was cached')

def install(workdir,settings=None,compatible_adapter_hashes=()):
    from functools import partial
    import utils.gemini_utils as gemini
    import utils.openai_utils as openai
    backend=CodexBackend(workdir,settings,compatible_adapter_hashes=compatible_adapter_hashes)
    # The upstream core defaults to JSON parsing. Some agents (notably the
    # outline) omit the parser argument; preserve that default while allowing
    # explicit LaTeX/mixed parsers to override it.
    gemini.call_gemini_with_contents=partial(backend.call,result_parsing_func=gemini.parse_gemini_json_results)
    def no_provider_client(*args,**kwargs):raise CodexBackendError('Direct model API clients are disabled in the Codex backend')
    gemini.get_genai_client=no_provider_client;openai.get_openai_client=no_provider_client
    def no_generated_images(*args,**kwargs):raise CodexBackendError('Use the prepared scientific figures; Codex image generation is not part of this adapter')
    gemini.generate_image_with_gemini=no_generated_images
    # The public Gemini-shaped wrappers resolve the replaced core at call time.
    # Generic routes must not send a gpt-named Codex model to the OpenAI API.
    import utils.llm_backend_utils as generic
    def options(kwargs):
        return_json=kwargs.pop('return_json',True)
        if not kwargs.get('result_parsing_func'):
            kwargs['result_parsing_func']=gemini.parse_gemini_json_results if return_json else (lambda x:x)
        return kwargs
    def text_call(prompt,model_name,**kwargs):
        return backend.call([prompt],model_name=model_name,**options(kwargs))
    def image_call(prompt,images,model_name,**kwargs):
        return gemini.call_gemini_with_images(prompt,images,model_name=model_name,**options(kwargs))
    def pdf_call(prompt,pdf_path,model_name,**kwargs):
        from google.genai import types
        return backend.call([types.Part.from_bytes(data=Path(pdf_path).read_bytes(),mime_type='application/pdf'),prompt],model_name=model_name,**options(kwargs))
    generic.call_llm_with_text_prompt=text_call;generic.call_llm_with_images=image_call;generic.call_llm_with_pdf=pdf_call
    import utils.scholar_utils as scholar
    from metadata_lookup import MetadataLookup
    if not hasattr(scholar,'_original_s2_title_search'):
        scholar._original_s2_title_search=scholar.s2_title_search
    backend.metadata=MetadataLookup(Path(workdir)/'metadata',scholar._original_s2_title_search)
    scholar.s2_title_search=backend.metadata.search
    return backend
