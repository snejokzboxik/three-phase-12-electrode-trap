"""Make checked TeX numbers, portable outcome tables and a source-data manifest."""
from pathlib import Path
import sys,json,csv,hashlib,re,argparse,zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from analyze_long_time_confinement import BASE,OUT,new_rows,source_rows,indicator,repvalues,stats,writecsv
ARTICLE=ROOT/'article/long_time_confinement'

def table(name,header,cols,rows,caption):
    folder=ARTICLE/'tables';folder.mkdir(exist_ok=True)
    text='\\begin{table}[htbp]\\centering\n\\caption{'+caption+'}\n\\begin{tabular}{'+cols+'}\\toprule\n'+header+'\\\\\\midrule\n'
    text+='\n'.join(' & '.join(map(str,r))+'\\\\' for r in rows)+'\n\\bottomrule\\end{tabular}\\end{table}\n'
    (folder/name).write_text(text,encoding='utf-8')

def read(name):return list(csv.DictReader((OUT/name).open(encoding='utf-8')))

def bibliography():
    seed=(ROOT/'paper_orchestra/manuscript/references.bib').read_text(encoding='utf-8')
    keys=['Paul1990','Wester2009','Boerboom1995','Konenkov2010','Hasegawa2005','Park2026','Hairer1993','Owen1997']
    blocks=re.split(r'(?=@(?:article|book|misc)\{)',seed)
    selected=[next(b for b in blocks if re.match(r'@\w+\{'+k+',',b)) for k in keys]
    selected+=['''@article{Bugrov2023,
 author={Bugrov, P. V. and Sysoev, A. A. and Konenkov, A. N. and Konenkov, N. V.},
 title={Properties of the multipole fields formed by round electrodes},
 journal={International Journal of Mass Spectrometry}, volume={490}, pages={117081},
 year={2023}, doi={10.1016/j.ijms.2023.117081}
}
''','''@article{Roberdel2018,
 author={Roberdel, V. and Leibfried, D. and Ullmo, D. and Landa, H.},
 title={Phase-space study of surface-electrode {Paul} traps: Integrable, chaotic, and mixed motions},
 journal={Physical Review A}, volume={97}, pages={053419}, year={2018},
 doi={10.1103/PhysRevA.97.053419}
}
''']
    # Add the checked DOI for the numerical-methods book.
    text='\n'.join(selected).replace('edition={2}, publisher={Springer}, year={1993}','edition={2}, publisher={Springer}, year={1993}, doi={10.1007/978-3-540-78862-1}')
    (ARTICLE/'references.bib').write_text('% Metadata checked against primary records and Crossref.\n'+text,encoding='utf-8')

def export_outcomes():
    destination=BASE/'individual_outcomes';destination.mkdir(exist_ok=True)
    for study,mesh,cap,N in [('matched',50,16,100000),('ablation',50,16,1000),('coupling',50,16,1000),('validation',50,64,100000),('validation',35,16,100000)]:
        rows=new_rows(study,mesh,cap,N);out=[]
        for r in rows:
            assert r['status'] in ['retained','escaped'],r
            if r['status']=='escaped':assert abs(np.linalg.norm(r['state'][:2])-1)<1e-7
            out.append(dict(scheme=r['scheme'],variant=r['variant'],id=r['id'],replicate=r['replicate'],status=r['status'],first_exit_RF=r['escape_RF'],censored_at_RF=r['reached_RF'] if r['status']=='retained' else '',final_x_R=r['state'][0],final_y_R=r['state'][1],final_vx_dimensionless=r['state'][2],final_vy_dimensionless=r['state'][3],wall_seconds=r['seconds'],config_hash=r['config_hash']))
        path=destination/f'{study}_h{mesh}_cap{cap}_N{N}.csv'
        with path.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    return destination

def archive_comparison():
    a={(r['scheme'],int(r['id'])):r for r in source_rows()};b=new_rows();rows=[]
    for s in 'RSD':
        rr=sorted([r for r in b if r['scheme']==s],key=lambda r:r['id'])
        for N in [1000,3000,10000,30000,100000]:
            aa=[a[(s,r['id'])] for r in rr];dif=np.array([indicator(x,N)-indicator(y,N) for x,y in zip(rr,aa)])
            rows.append(dict(scheme=s,N_RF=N,DOP853_retained=int(sum(indicator(x,N) for x in rr)),archive_retained=int(sum(indicator(x,N) for x in aa)),discordant=int(np.count_nonzero(dif)),net_difference_pp=float(dif.mean()*100)))
    writecsv('archive_vs_DOP853.csv',rows)

def interventions():
    rr=new_rows('ablation',N=1000);rows=[]
    for s in 'RS':
        for aa,bb in [('n4n8','n4'),('full','no8'),('full','n4n8')]:
            a=[r for r in rr if r['scheme']==s and r['variant']==aa];b=[r for r in rr if r['scheme']==s and r['variant']==bb]
            rows.append(dict(scheme=s,contrast=aa+'-'+bb,**stats(repvalues(a,1000,4)-repvalues(b,1000,4))))
    writecsv('within_scheme_interventions.csv',rows)

def numbers(preview):
    if preview:
        names=['RetentionR','RetentionS','RetentionD','GapRS','GapRSLo','GapRSHi',*[p+s for p in ['LateCount','EarlyCount','Late'] for s in 'RSD']]
        text='% LAYOUT PREVIEW ONLY: production not finalized\n'+''.join('\\newcommand{\\'+n+'}{pending}\n' for n in names)+'\\newcommand{\\PrimarySurvivalRows}{1000 & pending & pending & pending\\\\}\n'
        (ARTICLE/'numbers.tex').write_text(text);return
    survival=read('survival.csv');contrasts=read('paired_contrasts.csv');late=read('late_losses.csv');mac={}
    for s in 'RSD':
        r=next(r for r in survival if r['dataset']=='DOP853_matched' and r['scheme']==s and r['N_RF']=='100000')
        mac['Retention'+s]=f"{100*float(r['mean']):.2f}"
        r=next(r for r in late if r['dataset']=='DOP853_matched' and r['scheme']==s)
        mac['Late'+s]=f"{100*float(r['conditional_loss']):.2f}";mac['LateCount'+s]=r['lost_after_1000'];mac['EarlyCount'+s]=r['at_1000']
    r=next(r for r in contrasts if r['dataset']=='DOP853_matched' and r['contrast']=='R-S' and r['N_RF']=='100000')
    for n,k in [('GapRS','mean'),('GapRSLo','ci_low'),('GapRSHi','ci_high')]:mac[n]=f"{100*float(r[k]):.2f}"
    lines=[]
    for N in [1000,3000,10000,30000,100000]:
        counts=[next(r['retained'] for r in survival if r['dataset']=='DOP853_matched' and r['scheme']==s and int(r['N_RF'])==N) for s in 'RSD']
        lines.append(' & '.join([str(N),*counts])+'\\\\')
    text='% Generated from checked CSV; do not edit numeric claims manually.\n'+''.join('\\newcommand{\\'+n+'}{'+v+'}\n' for n,v in mac.items())+'\\newcommand{\\PrimarySurvivalRows}{\n'+'\n'.join(lines)+'\n}\n'
    (ARTICLE/'numbers.tex').write_text(text)

def supplement_tables(preview):
    if preview:
        table('validation.tex','Control & Scheme & n & Retained & Primary & Different','llrrrr',[], 'Production controls pending; layout preview.')
        table('tail_fits.tex','Scheme & Window & Model & Plateau & RMSE (pp)','llllr',[],'Production tail fits pending; layout preview.');return
    rows=read('long_validation.csv');selected=[r for r in rows if r['N_RF']=='100000']
    table('validation.tex','Control & Scheme & $n$ & Retained & Primary & Different','llrrrr',[[r['control'].replace('_',' / '),r['scheme'],r['n'],int(float(r['retained'])),int(float(r['primary_retained'])),r['discordant']] for r in selected], 'Long-horizon diagnostic subsets at $10^5$ RF. Primary means h50/cap16 on exactly these selected IDs; different counts discordant binary outcomes. The subset is not a random acceptance sample.')
    rows=read('tail_fits.csv');selected=[r for r in rows if r['dataset']=='DOP853_matched']
    output=[]
    for r in selected:
        label=r['model'].replace('_',' / ')+(' *' if r['optimizer_success']!='True' else '')
        output.append([r['scheme'],r['fit_start_RF'],label,f"{float(r['S_infinity']):.5f}",f"{float(r['RMSE_pp']):.4f}",f"{float(r['Sinf_delete_one_min']):.4f}--{float(r['Sinf_delete_one_max']):.4f}"])
    table('tail_fits.tex',r'Scheme & Start RF & Model & $S_\infty$ & RMSE (pp) & Delete-one range','lrllrl',output,'Descriptive matched-production tail fits. An asterisk marks an optimizer evaluation limit (candidate curve). RMSE compares nested curve values and is not a likelihood statistic. Delete-one ranges are sensitivity summaries, not confidence intervals; a fitted positive plateau is not evidence of permanent trapping.')

def raw_archive():
    paths=[]
    for folder in BASE.iterdir():
        if not folder.is_dir():continue
        trajectories=folder/'trajectories'
        if trajectories.exists():paths.extend(sorted(trajectories.glob('*.json')))
    paths+=sorted((BASE/'native_P4_archive_disagreements/checkpoints').rglob('*'))
    with zipfile.ZipFile(BASE/'checkpoints.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in paths:
            if path.is_file() and path.name!='run.lock':z.write(path,path.relative_to(BASE).as_posix())
    assert zipfile.ZipFile(BASE/'checkpoints.zip').testzip() is None
    # Core results, configs, code and numerical tables; no circular self hash.
    include=[p for p in BASE.rglob('*') if p.is_file() and 'trajectories' not in p.parts and 'checkpoints' not in p.parts and p.name not in ['MANIFEST_SHA256.json','run.lock'] and p.suffix not in ['.tmp']]
    include += [p for p in (ROOT/'scripts').glob('*long_time*.py')]
    include += [ROOT/'scripts/review_confinement_controls.py']
    include += [ROOT/'src/three_phase_trap/native/dop853_n48.cpp',ROOT/'outputs/article_control_study/v6/build/dop853_table.h']
    values={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in include}
    (BASE/'MANIFEST_SHA256.json').write_text(json.dumps(values,indent=2,sort_keys=True)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');p.add_argument('--pack-data',action='store_true');a=p.parse_args()
    ARTICLE.mkdir(parents=True,exist_ok=True);bibliography();numbers(a.preview);supplement_tables(a.preview)
    if not a.preview:
        export_outcomes();archive_comparison();interventions()
        if a.pack_data:raw_archive()
    print('Exported',ARTICLE,'preview' if a.preview else 'checked production')

if __name__=='__main__':main()
