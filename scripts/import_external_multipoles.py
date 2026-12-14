"""Import collaborator V6--V10 bytes without executing their code or changing V5."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path,PurePosixPath
import stat
import zipfile

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/pra_counterrotating_multipoles/external_v6_v10'


def sha(data):return hashlib.sha256(data).hexdigest()
def encode(value):return (json.dumps(value,indent=2,ensure_ascii=False,sort_keys=True)+'\n').encode('utf-8')
def frozen(path,data):
    if path.exists():
        if path.read_bytes()!=data:raise ValueError('Existing imported content differs: '+str(path))
    else:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)


def safe_member(name,root):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name or not p.parts or p.parts[0]!=root:
        raise ValueError('Unsafe/unexpected ZIP path: '+name)
    return p.as_posix()


def import_data(source):
    source=source.resolve();package=json.loads((source/'MANIFEST.json').read_text(encoding='utf-8-sig'))
    sums={}
    for line in (source/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        digest,name=line.split(maxsplit=1);sums[name.lstrip('*')]=digest
    all_files={};archives=[]
    # Validate every archive and inner checksum before writing any raw member.
    pending=[]
    for item in package:
        path=source/'archives'/item['file'];payload=path.read_bytes()
        if len(payload)!=item['bytes'] or sha(payload)!=item['sha256'] or sums['archives/'+item['file']]!=sha(payload):raise ValueError('Outer archive hash differs: '+path.name)
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:raise ValueError('ZIP CRC failure')
            members={};casefold=set()
            for entry in z.infolist():
                name=safe_member(entry.filename,item['root'])
                if stat.S_ISLNK(entry.external_attr>>16):raise ValueError('ZIP symlink refused')
                if entry.is_dir():continue
                if name.casefold() in casefold:raise ValueError('Duplicate/case-colliding ZIP member')
                casefold.add(name.casefold());members[name]=z.read(entry)
            manifest_name=item['root']+'/SHA256SUMS.txt';checked=set()
            for line in members[manifest_name].decode('utf-8-sig').splitlines():
                if not line.strip():continue
                expected,relative=line.split(maxsplit=1);relative=relative.lstrip('*')
                if relative.startswith('./'):relative=relative[2:]
                name=safe_member(item['root']+'/'+relative,item['root'])
                if name in checked or name not in members or sha(members[name])!=expected:raise ValueError('Inner checksum failure: '+name)
                checked.add(name)
            if checked!=set(members)-{manifest_name}:raise ValueError('Incomplete inner manifest')
            if len(z.infolist())!=item['entries'] or len(checked)!=item['manifest_checks']:raise ValueError('Declared counts differ')
            archives.append(dict(filename=path.name,bytes=len(payload),sha256=sha(payload),root=item['root'],members=len(members),verified_inner_entries=len(checked),CRC='PASS'))
            for name,data in members.items():
                if name in all_files:raise ValueError('Archives overlap at '+name)
                all_files[name]=dict(bytes=len(data),sha256=sha(data),source_archive=path.name)
                pending.append((OUT/'raw'/name,data))
    for path,data in pending:frozen(path,data)
    for name in ('README_MERGE_RU.md','MANIFEST.json','SHA256SUMS.txt'):
        data=(source/name).read_bytes();frozen(OUT/'source_package'/name,data)
        all_files['source_package/'+name]=dict(bytes=len(data),sha256=sha(data),source_archive='incoming package metadata')
    index=dict(schema=1,integration_date='2026-12-06',source_directory=str(source),
        scope='Original archive bytes preserved under raw; collaborator code copied as data and not executed; V5 untouched.',
        archives=archives,files={('raw/'+k if not k.startswith('source_package/') else k):v for k,v in sorted(all_files.items())},
        source_archives_stored_once='Original ZIPs retained in incoming directory; their members imported once, byte-for-byte.')
    frozen(OUT/'IMPORT_MANIFEST.json',encode(index));verify()


def verify():
    index=json.loads((OUT/'IMPORT_MANIFEST.json').read_text(encoding='utf-8'));total=0
    for name,row in index['files'].items():
        path=(OUT/name).resolve()
        if not path.is_relative_to(OUT.resolve()):raise ValueError('Manifest path outside import')
        data=path.read_bytes()
        if len(data)!=row['bytes'] or sha(data)!=row['sha256']:raise ValueError('Imported file changed: '+name)
        total+=len(data)
    print(json.dumps(dict(status='PASS',imported_files=len(index['files']),bytes=total,archives=len(index['archives']),new_RF=0,new_FEM=0),indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path);p.add_argument('--verify',action='store_true');a=p.parse_args()
    if a.verify:verify()
    elif a.source:import_data(a.source)
    else:p.error('Choose --source or --verify')
