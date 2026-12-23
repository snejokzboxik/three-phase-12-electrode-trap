from pathlib import Path
from theory_sources import base
import subprocess as sp,zipfile,csv,hashlib
D=base/'outputs/unified_retention_theory_audit'
root=base.parent
def write(name,header,rows):
    with (D/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
def refs():
    for p in sorted(root.iterdir()):
        if not ((p/'.git').exists() or p.name.endswith('.git')):continue
        lines=sp.check_output(['git','-C',str(p),'for-each-ref','--format=%(refname) %(objectname) %(subject)','refs/heads','refs/remotes'],stderr=sp.DEVNULL).decode().splitlines()
        for l in lines:
            yield p.name,*l.split(' ',2)
def local():
    for folder in ['research','rotating_multipole_v16','w','v18b19','counterrotating-motion-main','v17c10-research','v17c10-gitcopy','v17c14-theory','v17c15-theory-validation','v17c16-two-particle-oseen','12electrodes','counterrotating-motion-migration']:
        for f in (root/folder).rglob('*'):
            if f.suffix.lower() not in {'.tex','.md','.zip','.pdf','.py','.cpp'} or not f.is_file(): continue
            if any(t in f.parts for t in ['.git','.venv','site-packages']):continue
            yield f.relative_to(root).as_posix(),f.stat().st_size,hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
    for f in (Path.home()/'Downloads').iterdir():
        if f.name.startswith(('v11_confinement_maps_preliminary','V13_3_scientific_report','retention_v19_ru','PHYSSCR-159168_Stage')):
            yield '~/Downloads/'+f.name,f.stat().st_size,hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
            if f.suffix=='.zip':
                with zipfile.ZipFile(f) as z:print(f.name,len(z.namelist()),z.namelist()[:1])
if __name__=='__main__':
    write('LOCAL_REFS.csv',['copy','ref','sha','subject'],refs())
    write('LOCAL_FILES.csv',['path','bytes','sha256'],local())
