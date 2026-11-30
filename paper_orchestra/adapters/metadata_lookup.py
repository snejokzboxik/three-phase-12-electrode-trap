"""Conservative, audited Crossref fallback for unavailable Semantic Scholar metadata.

Only publisher-deposited metadata is used. Missing abstracts stay empty. This is
title verification, not a substitute for reading a paper or proving novelty.
"""
from pathlib import Path
from datetime import date
from difflib import SequenceMatcher
import hashlib,html,json,re,threading,unicodedata
import requests


def normalized(title):
    return ''.join(c for c in unicodedata.normalize('NFKD',title).casefold() if c.isalnum())


def eligible(item,title,year_hint,cutoff):
    candidate=item.get('title','')
    if SequenceMatcher(None,normalized(title),normalized(candidate)).ratio()<.94:return False
    year=item.get('year')
    if not year or (year_hint and int(year)!=int(year_hint)):return False
    if cutoff:
        parts=[int(p) for p in cutoff.split('-')]
        boundary=date(parts[0],parts[1] if len(parts)>1 else 1,parts[2] if len(parts)>2 else 1)
        # If only a year/month is known, its whole possible interval must precede
        # the cutoff. Do not invent a day to admit a borderline publication.
        pub=item.get('publicationDate') or str(year)
        pieces=[int(p) for p in pub.split('-')]
        if len(pieces)==1:return pieces[0]<boundary.year
        if len(pieces)==2:return (pieces[0],pieces[1])<(boundary.year,boundary.month)
        if date(*pieces)>=boundary:return False
    return True


def crossref_item(item):
    title=(item.get('title') or [''])[0]
    parts=(item.get('published') or {}).get('date-parts',[[]])[0]
    if not title or not parts or not item.get('DOI'):return None
    publication='-'.join(str(p) if i==0 else f'{p:02}' for i,p in enumerate(parts))
    venue=(item.get('container-title') or [''])[0]
    doi=item['DOI']
    # Remove JATS markup, retaining only text actually supplied by Crossref.
    abstract=html.unescape(re.sub('<[^>]+>',' ',item.get('abstract') or ''))
    abstract=' '.join(abstract.split())
    return dict(paperId='https://doi.org/'+doi,title=title,
        authors=[{'name':' '.join(filter(None,(a.get('given'),a.get('family')))) or a.get('name','')} for a in item.get('author',[])],
        venue=venue,year=parts[0],abstract=abstract,citationCount=None,
        journal={'name':venue,'volume':item.get('volume'),'pages':item.get('page')},
        publicationDate=publication,doi=doi,url='https://doi.org/'+doi,metadata_source='Crossref',
        abstract_status='publisher_metadata' if abstract else 'not_supplied')


class MetadataLookup:
    def __init__(self,folder,original,get=None):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.original=original;self.get=get or requests.get;self.lock=threading.Lock()

    def search(self,title_query,year_hint=None,cutoff_date=None):
        identity=dict(title=title_query,year=year_hint,cutoff=cutoff_date)
        key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        path=self.folder/(key+'.json')
        with self.lock:
            if path.exists():return json.loads(path.read_text(encoding='utf-8'))['result']
            trace=[];result=None
            try:
                candidate=self.original(title_query,year_hint,cutoff_date)
                if candidate and eligible(candidate,title_query,year_hint,cutoff_date):
                    result=dict(candidate,metadata_source='Semantic Scholar')
                trace.append({'source':'Semantic Scholar','accepted':result is not None})
            except Exception as exc:trace.append({'source':'Semantic Scholar','error_type':type(exc).__name__})
            if result is None:
                try:
                    response=self.get('https://api.crossref.org/works',params={'query.title':title_query,'rows':3},
                        headers={'User-Agent':'TrapPaperOrchestra/1.0 (bibliographic metadata verification)'},timeout=20)
                    trace.append({'source':'Crossref','http_status':response.status_code})
                    if response.status_code==200:
                        candidates=[crossref_item(x) for x in response.json().get('message',{}).get('items',[])]
                        matches=[x for x in candidates if x and eligible(x,title_query,year_hint,cutoff_date)]
                        unique={x['doi'].casefold():x for x in matches}
                        if len(unique)==1:result=next(iter(unique.values()))
                        trace.append({'source':'Crossref','matching_distinct_DOIs':len(unique)})
                except (requests.RequestException,ValueError,TypeError,KeyError) as exc:
                    trace.append({'source':'Crossref','error_type':type(exc).__name__})
            # Cache verified results only: transient outages must not become a
            # permanent negative cache on a later controlled restart.
            record=dict(query=identity,result=result,trace=trace)
            target=path if result else self.folder/(key+'.last_failure.json')
            target.write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
            return result
