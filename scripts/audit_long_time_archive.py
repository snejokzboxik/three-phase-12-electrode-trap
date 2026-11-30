"""Verify the supplied archive and reconcile its starts with the original cohort."""
from pathlib import Path,PurePosixPath
import argparse,csv,hashlib,json,platform,sys,zipfile
import numpy as np
import scipy
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/long_time_confinement/v1'
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'src'))
import run_acceptance_v12 as original

def sha_bytes(data):return hashlib.sha256(data).hexdigest()
def sha(path):return sha_bytes(path.read_bytes())
def dump(path,data):path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--archive',type=Path,required=True);args=parser.parse_args()
    target=OUT/'source_archive';target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.archive) as z:
        assert z.testzip() is None
        records=[]
        for line in z.read('SHA256SUMS.txt').decode('utf-8').splitlines():
            expected,name=line.split(maxsplit=1);name=name.lstrip('*')
            p=PurePosixPath(name)
            assert not p.is_absolute() and '..' not in p.parts and ':' not in name
            assert sha_bytes(z.read(name))==expected,name
            records.append(dict(path=name,sha256=expected))
        assert {r['path'] for r in records}==set(z.namelist())-{'SHA256SUMS.txt'}
        for name in z.namelist():
            p=PurePosixPath(name);assert not p.is_absolute() and '..' not in p.parts and ':' not in name
            output=target/name;output.parent.mkdir(parents=True,exist_ok=True);data=z.read(name)
            if output.exists():assert output.read_bytes()==data,'Existing imported file changed'
            else:output.write_bytes(data)
    supplied=np.loadtxt(target/'starts_p8.csv',delimiter=',',skiprows=1)
    binary=np.fromfile(target/'starts.bin',dtype='<f8').reshape(-1,4)
    np.testing.assert_array_equal(supplied,binary)
    generated=np.vstack([original._generate_samples(k,8,121112,0,.0075,5)[0] for k in range(8)])
    difference=np.abs(supplied-generated)
    per_coordinate=np.max(difference,axis=0)
    assert supplied.shape==(2048,4) and np.max(difference)<1e-14
    summary=[]
    for norm in ('equal','matched'):
        for n in (1000,3000,10000,30000,100000):
            path=target/f'{norm}_simd_s32_n2048_N{n}.csv'
            rows=list(csv.DictReader(path.open()))
            assert len(rows)==6144
            for scheme in 'RSD':
                cohort=[r for r in rows if r['scheme']==scheme]
                assert len(cohort)==2048 and {int(r['id']) for r in cohort}==set(range(2048))
                unresolved=sum(int(r['status'])==2 for r in cohort)
                retained=sum(int(r['status'])==0 for r in cohort)
                assert unresolved==0
                summary.append(dict(normalization=norm,horizon_RF=n,scheme=scheme,retained=retained,total=2048,unresolved=unresolved))
    # Directly compare the manually transferred coefficients with JSON; do not
    # execute the imported Python code or its compiler directives.
    import ast
    syntax=ast.parse((target/'run.py').read_text(encoding='utf-8'))
    arrays={}
    for node in syntax.body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('rs','rc','ds'):
            arrays[node.targets[0].id]=np.asarray(ast.literal_eval(node.value.args[0]))
    fields={}
    for name in ('R','D'):
        q=json.loads((ROOT/f'paper_orchestra/manuscript/supporting_data/RF_{name}_quadratures_h50.json').read_text())
        fields[name]=np.asarray(q['cosine_real'])+1j*np.asarray(q['cosine_imag'])
        fields[name+'_s']=np.asarray(q['sine_real'])+1j*np.asarray(q['sine_imag'])
    reconstructions={}
    rc=np.zeros(49,dtype=complex);rs=np.zeros(49,dtype=complex);ds=np.zeros(49,dtype=complex)
    for i,value in enumerate(arrays['rc']):rc[4*(i+1)]=1j*value
    for i,value in enumerate(arrays['rs']):rs[4*(i+1)]=value
    for i,value in enumerate(arrays['ds']):ds[6+12*i]=value
    for name,actual,reference in [('R_cos',rc,fields['R']),('R_sin',rs,fields['R_s']),('D_sin',ds,fields['D_s'])]:
        reconstructions[name]=dict(max_coefficient_difference=float(np.max(np.abs(actual-reference))),
            difference_L1=float(np.sum(np.abs(actual-reference))))
    report=dict(archive_sha256=sha(args.archive),verified_members=len(records),archive_files=len(records)+1,
        starts_shape=list(supplied.shape),binary_csv_exact=True,original_sobol_coordinate_order=['x/R','y/R','vx/(R*Omega)','vy/(R*Omega)'],
        original_generator_max_coordinate_difference=per_coordinate.tolist(),same_order=True,
        bitwise_equal_to_original=bool(np.array_equal(supplied,generated)),
        reconstructed_coefficient_comparison=reconstructions,counts=summary,
        dependencies=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        original_generator_sha256=sha(ROOT/'scripts/run_acceptance_v12.py'))
    dump(OUT/'archive_audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('counts',)},indent=2,ensure_ascii=False))

if __name__=='__main__':main()
