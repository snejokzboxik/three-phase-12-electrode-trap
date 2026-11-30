"""Independent provenance/normalization audit prompted by manuscript review.

Reads the exact curve sources, compares IDs, and evaluates the zero-drive
endpoint analytically. No archived field or trajectory record is modified.
"""
from pathlib import Path
import csv,json,hashlib,math
import numpy as np
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/long_time_confinement/v1'
OUT=BASE/'review_controls'
HORIZONS=[1000,3000,10000,30000,100000]

def read(path):return list(csv.DictReader(path.open(encoding='utf-8')))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def audit(*,verbose=True):
    OUT.mkdir(parents=True,exist_ok=True)
    primary=BASE/'individual_outcomes/matched_h50_cap16_N100000.csv'
    rr={int(r['id']):r for r in read(primary) if r['scheme']=='R'}
    assert sorted(rr)==list(range(2048))
    survival=read(BASE/'analysis/survival.csv')
    comparisons=[];source_files={primary.relative_to(ROOT).as_posix():sha(primary)}
    identical_archive=True
    for N in HORIZONS:
        epath=BASE/f'source_archive/equal_simd_s32_n2048_N{N}.csv'
        mpath=BASE/f'source_archive/matched_simd_s32_n2048_N{N}.csv'
        eq={int(r['id']):r for r in read(epath) if r['scheme']=='R'}
        ma={int(r['id']):r for r in read(mpath) if r['scheme']=='R'}
        assert sorted(eq)==sorted(ma)==list(range(2048))
        identical_archive=identical_archive and eq==ma
        def retained_new(r):return r['status']=='retained' or float(r['first_exit_RF'])>N+1e-7
        a={i for i,r in rr.items() if retained_new(r)}
        b={i for i,r in eq.items() if int(r['status'])==0}
        assert len(a)==int(next(r['retained'] for r in survival if r['dataset']=='DOP853_matched' and r['scheme']=='R' and int(r['N_RF'])==N))
        assert len(b)==int(next(r['retained'] for r in survival if r['dataset']=='archive_equal' and r['scheme']=='R' and int(r['N_RF'])==N))
        comparisons.append(dict(N_RF=N,DOP853_R_retained=len(a),equal_archive_R_retained=len(b),common_survivors=len(a&b),DOP853_only_ids=sorted(a-b),archive_only_ids=sorted(b-a),discordant=len(a^b)))
        for path in [epath,mpath]:source_files[path.relative_to(ROOT).as_posix()]=sha(path)
    assert identical_archive,'Archive equal/matched R duplication changed'
    assert comparisons[-1]['discordant']>0,'Expected distinct independent outcomes'
    write('R_curve_comparison.csv',comparisons)
    N=100000
    eqd=sorted([r for r in read(BASE/f'source_archive/equal_simd_s32_n2048_N{N}.csv') if r['scheme']=='D'],key=lambda r:int(r['id']))
    mad=sorted([r for r in read(BASE/f'source_archive/matched_simd_s32_n2048_N{N}.csv') if r['scheme']=='D'],key=lambda r:int(r['id']))
    assert [int(r['id']) for r in eqd]==[int(r['id']) for r in mad]==list(range(2048))
    assert all(a['replicate']==b['replicate'] for a,b in zip(mad,eqd))
    deltas=np.array([np.mean([int(a['status']=='0')-int(b['status']=='0') for a,b in zip(mad,eqd) if int(a['replicate'])==k]) for k in range(8)])
    hw=float(t.ppf(.975,7)*deltas.std(ddof=1)/np.sqrt(8));delta=float(deltas.mean())
    starts=np.loadtxt(BASE/'source_archive/starts_p8.csv',delimiter=',',skiprows=1)
    r=starts[:,:2];v=starts[:,2:];v2=np.sum(v*v,axis=1);rv=np.sum(r*v,axis=1);r2=np.sum(r*r,axis=1)
    assert np.all(v2>0) and np.all(r2<1)
    # Positive solution of |rho0 + v*tau|^2 = 1, expressed in RF cycles.
    exit_rf=(-rv+np.sqrt(rv*rv+v2*(1-r2)))/v2/(2*np.pi)
    boundary_error=float(np.max(abs(np.linalg.norm(r+v*(2*np.pi*exit_rf[:,None]),axis=1)-1)))
    assert np.all(exit_rf>0) and boundary_error<2e-12
    n0=int(np.sum(exit_rf>N));n250=sum(r['status']=='0' for r in eqd);n756=sum(r['status']=='0' for r in mad)
    assert n0<n250 and n756<n250
    write('D_voltage_endpoints.csv',[dict(voltage_V=U,N_RF=N,n=2048,retained=n,method=method) for U,n,method in [(0,n0,'exact ballistic'),(250,n250,'archive Yoshida-32'),(755.6575063,n756,'archive Yoshida-32')]])
    result=dict(R_source_sha256=source_files,R_curve_comparison=comparisons,
        archive_equal_and_matched_R_records_identical=identical_archive,
        fig4a_R_source='DOP853_matched in analysis/survival.csv, checked against individual_outcomes/matched_h50_cap16_N100000.csv',
        fig4b_R_source='archive_equal in analysis/survival.csv, checked against equal_simd_s32_n2048_N*.csv',
        final_R_count_agreement_is_not_identity=True,
        R_late_losses=dict(DOP853=dict(at_1000=comparisons[0]['DOP853_R_retained'],lost=comparisons[0]['DOP853_R_retained']-comparisons[-1]['DOP853_R_retained']),archive=dict(at_1000=comparisons[0]['equal_archive_R_retained'],lost=comparisons[0]['equal_archive_R_retained']-comparisons[-1]['equal_archive_R_retained'])),
        D_archive_755_minus_250=dict(difference_pp=100*delta,ci95_pp=[100*(delta-hw),100*(delta+hw)],replicate_differences=deltas.tolist()),
        D_zero_drive=dict(method='exact ballistic, same 2048 imported instantaneous starts',retained_at_100000=n0,max_exit_RF=float(exit_rf.max()),max_aperture_equation_error=boundary_error,starts_sha256=sha(BASE/'source_archive/starts_p8.csv')),
        D_claim_scope='Nonmonotone empirical response on 0,250,755.6575063 V endpoints at 100000 RF. No positive-voltage optimum, resonant mechanism, or universal overdrive threshold established.')
    (OUT/'control_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    if verbose:print(json.dumps({k:v for k,v in result.items() if k!='R_source_sha256'},indent=2),flush=True)
    return result

if __name__=='__main__':audit()
