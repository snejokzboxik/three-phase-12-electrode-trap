"""Cache public primary papers for the bounded V5 literature check, not for redistribution."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[3]
CACHE=ROOT/"tmp/pdfs/pra_v5_B"
OUT=ROOT/"outputs/pra_counterrotating_multipoles/v5/analysis/theory"
SOURCES={
    "hasegawa2005":("10.1103/PhysRevA.72.043403","https://tf.nist.gov/general/pdf/2072.pdf"),
    "park2026v1":("10.1103/sxc6-199m","https://arxiv.org/pdf/2607.21511v1"),
    "wester2009v2":("10.1088/0953-4075/42/15/154001","https://arxiv.org/pdf/0902.0475v2"),
    "roberdel2018v2":("10.1103/PhysRevA.97.053419","https://arxiv.org/pdf/1804.01952v2"),
    "majima2012":("10.1103/PhysRevA.85.053414","https://pure.mpg.de/rest/items/item_1838635_7/component/file_1838634/content"),
}


def fetch(item):
    key,(doi,url)=item
    path=CACHE/f"{key}.pdf"
    try:
        if not path.exists():
            request=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"})
            data=urllib.request.urlopen(request,timeout=45).read()
            if not data.startswith(b"%PDF"):
                raise ValueError(f"Not a public PDF: {key}")
            path.write_bytes(data)
    except Exception as error:
        return dict(key=key,doi=doi,url=url,access="local_download_failed",
                    error=f"{type(error).__name__}: {error}",checked_date_Moscow="2026-12-05")
    data=path.read_bytes()
    return dict(key=key,doi=doi,url=url,cache_path=path.relative_to(ROOT).as_posix(),
                bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
                access="public_full_text",checked_date_Moscow="2026-12-05")


if __name__=="__main__":
    CACHE.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(fetch,SOURCES.items()))
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"literature_sources.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(results,indent=2))
