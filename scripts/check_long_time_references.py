"""Read-only DOI metadata checks against the primary Crossref registry."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request,urllib.parse,json,time
ROOT=Path(__file__).resolve().parents[1]
DOIS=['10.1103/RevModPhys.62.531','10.1088/0953-4075/42/15/154001',
 '10.1016/0168-1176(95)04218-A','10.1016/j.ijms.2009.10.007','10.1016/j.ijms.2023.117081',
 '10.1103/PhysRevA.72.043403','10.1103/sxc6-199m','10.1103/PhysRevA.97.053419',
 '10.1137/S0036142994277468','10.1007/978-3-540-78862-1',
 '10.1088/1402-4896/ace93e','10.1088/1402-4896/ada9af','10.1088/1402-4896/adc84e',
 '10.1016/j.ijms.2024.117217','10.1103/PhysRevA.111.013120',
 '10.1103/PhysRevE.107.054215','10.1103/PhysRevE.109.024201',
 '10.1088/1361-6455/ad838a','10.1088/1367-2630/adc6b0','10.1063/5.0166169','10.1063/5.0160407',
 '10.1088/1367-2630/ac5759']
def fetch(doi):
    url='https://api.crossref.org/works/'+urllib.parse.quote(doi,safe='')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'RFTrapReferenceAudit/1.0'}),timeout=25) as stream:
                m=json.load(stream)['message']
            return dict(doi=doi,status='verified',title=m.get('title'),journal=m.get('container-title'),authors=m.get('author'),published=m.get('published'),type=m.get('type'),volume=m.get('volume'),page=m.get('page'),article_number=m.get('article-number'),url=m.get('URL'))
        except Exception as e:
            error=str(e);time.sleep(.5)
    return dict(doi=doi,status='unverified',error=error)
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=4) as pool:rows=list(pool.map(fetch,DOIS))
    path=ROOT/'outputs/long_time_confinement/v1/reference_metadata.json';path.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for r in rows:print(r['status'],r['doi'],r.get('title',r.get('error')))
