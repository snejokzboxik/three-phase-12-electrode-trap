from pathlib import Path
import numpy as np,pandas as pd,json
from scipy.stats import t,spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import ScalarFormatter,FixedLocator,FixedFormatter,MultipleLocator
B=Path('../geometry_mechanism_v2');O=Path('figures');O.mkdir(exist_ok=True)
T=t.ppf(.975,3)/2

def load(paths):return pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
def validate(df,n):
 assert len(df)==n*1024 and not df.duplicated(['case','id']).any() and df.groupby('case').id.nunique().eq(1024).all()
 assert df.status.isin([0,1,2]).all() and (df.loc[df.status==1,'exit_rf']>=0).all() and (df.loc[df.status==1,'exit_rf']<=1000).all()
 assert df.loc[df.status==0,'exit_rf'].eq(-1).all()
def reps(df):return df.assign(ret=df.status.eq(0),rep=df.id//256).groupby(['case','rep']).ret.mean().unstack()
def stat(df):
 g=reps(df);s=pd.DataFrame({'retained':(g.mean(1)*1024).round().astype(int),'fraction':g.mean(1),'ci_half':g.std(1,ddof=1)*T,'numerical_error':df.groupby('case').status.apply(lambda x:(x==2).sum())});return s.reset_index()
def paired(a,b):
 u=a.merge(b,on='id',suffixes=('_a','_b'),validate='one_to_one');d=(u.status_a.eq(0).astype(int)-u.status_b.eq(0).astype(int));p=d.groupby(u.id//256).mean();both=u.status_a.eq(1)&u.status_b.eq(1);dt=(u.loc[both,'exit_rf_a']-u.loc[both,'exit_rf_b']).abs();return dict(n=len(u),retained_a=int(u.status_a.eq(0).sum()),retained_b=int(u.status_b.eq(0).sum()),delta_pp=100*d.mean(),ci_half_pp=100*p.std(ddof=1)*T,mismatches=int((u.status_a!=u.status_b).sum()),joint_escapes=int(both.sum()),median_abs_exit_diff_RF=float(dt.median()) if len(dt) else None,p95_abs_exit_diff_RF=float(dt.quantile(.95)) if len(dt) else None,numerical_errors_a=int(u.status_a.eq(2).sum()),numerical_errors_b=int(u.status_b.eq(2).sum()))
x=load([f'rf_64_{a}_{b}.csv' for a,b in [(0,80),(80,160),(160,240),(240,303)]]);validate(x,303);d=pd.read_csv('design.csv');s=stat(x).merge(d);s['epsilon_max']=s.Emax_eV/(250/float(d.query('panel=="hardware" and U==250 and scheme=="R"').kappa.iloc[0]));s.to_csv('scan_summary.csv',index=False);g=reps(x);g.to_csv('scan_scrambles.csv');rows=[]
for (E,l),v in s[s.panel=='map'].groupby(['Emax_eV','lambda']):
 z=v.set_index('scheme');a,b=int(z.loc['R','case']),int(z.loc['S','case']);rows.append(dict(Emax_eV=E,epsilon_max=z.loc['R','epsilon_max'],lambda_=l,kappa_R=z.loc['R','kappa'],case_R=a,case_S=b,case_D=int(z.loc['D','case']),**paired(x[x.case==a],x[x.case==b])))
mapc=pd.DataFrame(rows);mapc.to_csv('map_paired_R_minus_S.csv',index=False)
h=s[s.panel=='hardware'];hc=[]
for U,v in h.groupby('U'):
 for A,C in [('R','D'),('R','S'),('D','S')]:
  z=v.set_index('scheme');hc.append(dict(U=U,contrast=A+'-'+C,**paired(x[x.case==z.loc[A,'case']],x[x.case==z.loc[C,'case']])))
pd.DataFrame(hc).to_csv('hardware_paired.csv',index=False)
y=pd.read_csv('holdout/rf_128_0_6.csv');validate(y,6);yh=stat(y).merge(pd.read_csv('holdout/design.csv')).merge(d,left_on='original_case',right_on='case',suffixes=('','_original'));yh.to_csv('hardware_holdout_summary.csv',index=False);hh=[]
for U,v in yh.groupby('U'):
 for A,C in [('R','D'),('R','S'),('D','S')]:
  z=v.set_index('scheme');hh.append(dict(U=U,contrast=A+'-'+C,**paired(y[y.case==z.loc[A,'case']],y[y.case==z.loc[C,'case']])))
pd.DataFrame(hh).to_csv('hardware_holdout_paired.csv',index=False)
c64=pd.read_csv('controls/rf_64_0_24.csv');c128=pd.read_csv('controls/rf_128_0_24.csv');validate(c64,24);validate(c128,24);cd=pd.read_csv('control_design.csv');dop16=load(['dop_16_0_10.csv','dop_16_1_9.csv']);dop64=load(['dop_64_0_10.csv','dop_64_1_11.csv']);validate(dop16,12);validate(dop64,6)
cs=[]
for label,a,b,ids in [('Yoshida 128 minus 64',c128,c64,range(24)),('DOP853 cap16 minus Yoshida128',dop16,c128,range(12)),('DOP853 cap64 minus cap16',dop64,dop16,[0,1,2,3,10,11])]:
 for i in ids:cs.append(dict(comparison=label,case=i,**paired(a[a.case==i],b[b.case==i])))
for cap,z in [(16,dop16),(64,dop64)]:
 for i,j in [(0,1),(2,3),(10,11)]:cs.append(dict(comparison=f'DOP853 h35 minus h50 cap{cap}',case=i,**paired(z[z.case==j],z[z.case==i])))
cs=pd.DataFrame(cs).merge(cd);cs.to_csv('convergence_paired.csv',index=False)
for cap,z in [(16,dop16),(64,dop64)]:stat(z).merge(cd).to_csv(f'dop_cap{cap}_summary.csv',index=False)
cut=pd.read_csv('cutoff/rf_128_0_16.csv');validate(cut,16);ctd=pd.read_csv('cutoff/design.csv');cts=[]
for i in range(0,16,2):cts.append(dict(case=i,**paired(cut[cut.case==i+1],cut[cut.case==i])))
pd.DataFrame(cts).merge(ctd).to_csv('cutoff_paired.csv',index=False);stat(cut).merge(ctd).to_csv('cutoff_summary.csv',index=False)
ab=pd.read_csv('dop_ablation.csv');validate(ab,6);ab=pd.concat([ab,dop16[dop16.case==0].assign(case=32),dop16[dop16.case==2].assign(case=33)],ignore_index=True);validate(ab,8);ab.to_csv('dop_baseline_ablation_all.csv',index=False)
# Paired harmonic interventions; same R/S within every start, not unpaired confidence intervals.
abl=[]
for sch,base,plus,full,no8 in [('R',28,30,32,34),('S',29,31,33,35)]:
 for a,b,name in [(plus,base,'add n8'),(full,no8,'restore n8'),(full,plus,'full minus n4+n8')]:abl.append(dict(scheme=sch,contrast=name,**paired(ab[ab.case==a],ab[ab.case==b])))
pd.DataFrame(abl).to_csv('ablation_paired.csv',index=False)
av=pd.read_csv(B/'avg_h0.25_28_35.csv');m=av.merge(ab[['case','id','status','exit_rf']].rename(columns={'status':'RF_status','exit_rf':'RF_exit_rf'}),on=['case','id'],validate='many_to_one');rows=[]
for (i,mod),v in m.groupby(['case','model']):
 for event,ex in [('center','center_exit_rf'),('reconstructed','rec_exit_rf')]:
  pred=np.where(v[ex]>=0,0,np.where((v.center_exit_rf<0)&(v.status==0),1,-1));ret=v.RF_status.eq(0).to_numpy();tp=int(((pred==1)&ret).sum());tn=int(((pred==0)&~ret).sum());fr=int(((pred==1)&~ret).sum());fe=int(((pred==0)&ret).sum());unk=int((pred==-1).sum());diff=(pred==1).astype(int)-ret.astype(int);pp=pd.Series(diff,index=v.index).groupby(v.id//256).mean();rows.append(dict(case=i,model=mod,event=event,RF_retained=int(ret.sum()),model_retained=int((pred==1).sum()),unknown=unk,true_retention=tp,true_escape=tn,false_retention=fr,false_escape=fe,agreement_all=(tp+tn)/1024,delta_pp_lower=100*diff.mean(),ci_half_pp_lower=100*pp.std(ddof=1)*T,energy_drift_p99=v.energy_rel_max.quantile(.99)))
mm=pd.DataFrame(rows).merge(pd.read_csv(B/'cases.csv'));mm.to_csv('M2_M3_vs_DOP853.csv',index=False)
energy=pd.read_csv(B/'energy_predictions.csv').drop(columns='ret').merge(ab[['case','id','status']],on=['case','id']);energy['RF_retained']=energy.status.eq(0);ee=[]
for i,v in energy.groupby('case'):
 b=v.blocked;r=v.RF_retained;ee.append(dict(case=i,blocked=int(b.sum()),blocked_RF_escaped=int((b&~r).sum()),blocked_RF_retained=int((b&r).sum()),RF_retained_not_blocked=int((~b&r).sum()),blocked_center_escaped=int((b&v.center_pred.eq(0)).sum()),blocked_rec_escaped=int((b&v.rec_pred.eq(0)).sum())))
pd.DataFrame(ee).to_csv('energy_vs_DOP853.csv',index=False)
# Publication graphics: no decorative smoothing of discrete scan cells; 180 mm two-column figures.
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix','font.size':9,'axes.labelsize':9,'axes.titlesize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.linewidth':.7,'xtick.direction':'in','ytick.direction':'in','xtick.major.size':3,'ytick.major.size':3,'xtick.top':True,'ytick.right':True,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':400,'figure.dpi':150,'axes.spines.top':True,'axes.spines.right':True})
COL={'R':'#0072B2','S':'#D55E00','D':'#009E73'};MARK={'R':'o','S':'s','D':'^'}
def save(fig,name):
 for fmt in ['pdf','svg','png']:fig.savefig(O/f'{name}.{fmt}',bbox_inches='tight',pad_inches=.035)
 plt.close(fig)
def tag(ax,a):ax.text(.015,.985,a,transform=ax.transAxes,va='top',ha='left',fontweight='bold',fontsize=10,bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1.2))
# Map as 4×20 cells, energy limits are discrete categories, not continuous interpolation.
fig,axs=plt.subplots(2,2,figsize=(7.15,5.05),layout='constrained');mp=s[s.panel=='map'];L=np.sort(mp['lambda'].unique());Es=np.sort(mp.Emax_eV.unique());mid=np.sqrt(L[1:]*L[:-1]);edges=np.r_[L[0]**2/mid[0],mid,L[-1]**2/mid[-1]];Ey=np.arange(5);names=['Rotating octupole (R)','Standing octupole (S)','Dodecapole (D; $U_D=U_R$)','Paired contrast $S_R-S_S$'];
for j,(ax,sch) in enumerate(zip(axs.flat,['R','S','D','gap'])):
 if sch=='gap':Z=mapc.pivot(index='Emax_eV',columns='lambda_',values='delta_pp').loc[Es,L].values;vmax=70;label='Difference (percentage points)';cmap='magma'
 else:Z=100*mp[mp.scheme==sch].pivot(index='Emax_eV',columns='lambda',values='fraction').loc[Es,L].values;vmax=100;label='Retained (%)';cmap='viridis'
 im=ax.pcolormesh(edges,Ey,Z,cmap=cmap,vmin=0,vmax=vmax,shading='flat',edgecolor='none',rasterized=False);ax.set_xscale('log');ax.set_xticks([.25,.5,1,2,4],['0.25','0.5','1','2','4']);ax.set_yticks(np.arange(4)+.5,[str(i).rstrip('0').rstrip('.') for i in Es]);ax.set_title(names[j],pad=5);ax.set_xlabel(r'$\lambda=\kappa_R/\kappa_{R,0}$');ax.set_ylabel(r'$E_{\max}$ (eV)');ax.axvline(1,color='white',lw=.65,ls='--',alpha=.9);tag(ax,'('+chr(97+j)+')');cb=fig.colorbar(im,ax=ax,pad=.025,shrink=.94);cb.set_label(label);ax.tick_params(which='minor',bottom=False,top=False)
save(fig,'Fig01_retention_atlas')
fig,ax=plt.subplots(figsize=(3.55,2.65),layout='constrained')
for sch in 'RSD':
 v=h[h.scheme==sch].sort_values('U');ax.errorbar(v.U,100*v.fraction,yerr=100*v.ci_half,color=COL[sch],marker=MARK[sch],ms=3,mew=.7,mfc='white',lw=1.1,capsize=1.5,label=sch);q=yh[yh.scheme==sch];ax.errorbar(q.U,100*q.fraction,yerr=100*q.ci_half,fmt=MARK[sch],ms=4.1,mfc=COL[sch],mec='k',mew=.5,color=COL[sch],capsize=2,ls='none')
ax.set(xlabel='Peak electrode voltage (V)',ylabel='Retained after 1000 RF (%)',xlim=(-4,256),ylim=(-3,103));ax.legend(ncol=3,loc='upper left',frameon=False);ax.text(.03,.73,'Open: primary ensemble\nFilled: new scrambles',transform=ax.transAxes,fontsize=7);save(fig,'Fig02_equal_voltage')
geo=pd.read_csv(B/'geometry_summary.csv').sort_values('rod_mm');fig,axs=plt.subplots(1,3,figsize=(7.15,2.52),layout='constrained');a,b,c=axs
for sch in 'RS':a.errorbar(geo.rod_mm,100*geo[f'rf_survival_{sch}'],yerr=100*geo[f'ci_half_{sch}'],color=COL[sch],marker=MARK[sch],ms=3,mfc='white',lw=1,capsize=1.5,label=sch)
a.set(xlabel='Rod radius (mm)',ylabel='Retained (%)',ylim=(0,100));a.legend(loc='center right',frameon=False);tag(a,'(a)')
b.plot(geo.rod_mm,geo.two_mode_barrier_eV_S,'o-',ms=3,mfc='white',lw=1,color='#555555',label='$n=4,8$');b.plot(geo.rod_mm,geo.full_grid401_barrier_eV_S,'s-',ms=3,mfc='white',lw=1,color=COL['S'],label='N48');b.set(xlabel='Rod radius (mm)',ylabel='Barrier height (eV)');b.legend(frameon=False,loc='upper right');tag(b,'(b)')
sc=c.scatter(geo.full_grid401_barrier_eV_S,100*geo.rf_survival_S,c=geo.rod_mm,cmap='cividis',s=24,edgecolor='k',linewidth=.3);c.set(xlabel='N48 barrier (eV)',ylabel='Standing retention (%)');cb=fig.colorbar(sc,ax=c,pad=.02);cb.set_label('Rod radius (mm)');c.text(.05,.90,r'$r_s=0.993$',transform=c.transAxes,fontsize=8);tag(c,'(c)');save(fig,'Fig03_geometry_barrier')
fig,axs=plt.subplots(1,2,figsize=(7.15,2.65),layout='constrained',sharey=True);labels=['$n=4$','$n=4,8$','N48','N48−$n=8$'];p=np.arange(4);w=.23
for ax,sch,ids in zip(axs,'RS',[[28,30,32,34],[29,31,33,35]]):
 vals=mm.set_index(['case','model','event']);rf=[100*vals.loc[(i,2,'center'),'RF_retained']/1024 for i in ids];m2=[100*vals.loc[(i,2,'center'),'model_retained']/1024 for i in ids];m3=[100*vals.loc[(i,3,'reconstructed'),'model_retained']/1024 for i in ids];ax.bar(p-w,rf,w,color=COL[sch],label='RF DOP853');ax.bar(p,m2,w,facecolor='white',edgecolor='#555555',hatch='///',lw=.7,label='M2');ax.bar(p+w,m3,w,color='#999999',edgecolor='black',lw=.3,label='M3');ax.set_xticks(p,labels);ax.set_title('Rotating' if sch=='R' else 'Standing');ax.set_ylim(0,105);ax.set_ylabel('Retained (%)');tag(ax,'(a)' if sch=='R' else '(b)')
axs[0].legend(frameon=False,loc='lower left');save(fig,'Fig04_mechanism')
# Map sections for each energy, avoiding visual interpolation of uncalculated points in the heatmap.
fig,axs=plt.subplots(2,2,figsize=(7.15,4.55),layout='constrained',sharex=True,sharey=True)
for j,(ax,E) in enumerate(zip(axs.flat,Es)):
 for sch in 'RS':
  v=mp[(mp.Emax_eV==E)&(mp.scheme==sch)].sort_values('lambda');ax.errorbar(v['lambda'],100*v.fraction,yerr=100*v.ci_half,color=COL[sch],marker=MARK[sch],mfc='white',ms=2.7,lw=1,capsize=1.1,label=sch)
 ax.set_xscale('log');ax.set_xticks([.25,.5,1,2,4],['0.25','0.5','1','2','4']);ax.set_ylim(0,103);ax.set_title(f'$E_{{\\max}}={E:g}$ eV');ax.set_xlabel(r'$\lambda$');ax.set_ylabel('Retained (%)');tag(ax,'('+chr(97+j)+')')
axs[0,0].legend(frameon=False,loc='lower left');save(fig,'FigS1_map_sections')
# Convergence plot only baseline matched, signed deltas; numerical sensitivity is not a statistical CI.
fig,ax=plt.subplots(figsize=(3.55,2.5),layout='constrained');cc=cs[cs.comparison.str.startswith('DOP853') & cs.case.isin([0,1,2,3,10,11])];labs=['cap64−cap16 h50','cap64−cap16 h35','h35−h50 cap16','h35−h50 cap64'];
for j,sch in enumerate('RSD'):
 v=[]
 for lab in labs:
  if lab.startswith('cap'):
   mesh=lab.split()[-1];z=cc[(cc.comparison=='DOP853 cap64 minus cap16')&(cc.scheme==sch)&(cc.label=='base_'+mesh)]
  else:z=cc[(cc.comparison=='DOP853 h35 minus h50 '+lab.split()[-1])&(cc.scheme==sch)]
  v.append(z.delta_pp.iloc[0])
 ax.plot(np.arange(4)+(j-1)*.10,v,marker=MARK[sch],ms=4,lw=0,color=COL[sch],label=sch)
ax.axhline(0,color='.6',lw=.7);ax.set_xticks(range(4),['Step\nh50','Step\nh35','Mesh\ncap16','Mesh\ncap64']);ax.set_ylabel('Change in retained (p.p.)');ax.set_ylim(-.8,.8);ax.legend(ncol=3,frameon=False,loc='upper left');save(fig,'FigS2_convergence')
fig,ax=plt.subplots(figsize=(3.55,2.6),layout='constrained');v=energy[energy.case==33];bins=np.linspace(-1.5,7,45)
for r,col,name in [(True,COL['R'],'RF retained'),(False,COL['S'],'RF escaped')]:ax.hist(v.loc[v.RF_retained==r,'margin401'],bins=bins,histtype='step',linewidth=1.2,color=col,label=name)
ax.axvline(0,ls='--',lw=.8,c='black');ax.set(xlabel=r'$H_{\mathrm{eff}}-B_{\mathrm{grid}}$ (eV)',ylabel='Initial conditions');ax.legend(frameon=False);save(fig,'FigS3_energy_accessibility')
counts={'scan':len(x),'fixed_step_controls':len(c64)+len(c128),'dop_controls':len(dop16)+len(dop64),'dop_ablation_extra':len(ab)-2048,'cutoff':len(cut),'new_scrambles':len(y)};counts['total']=sum(counts.values());assert counts['total']==406528
summary={'counts':counts,'all_numerical_errors':int(sum((z.status==2).sum() for z in [x,c64,c128,dop16,dop64,ab[~ab.case.isin([32,33])],cut,y])),'map_min_delta_pp':float(mapc.delta_pp.min()),'map_max_delta_pp':float(mapc.delta_pp.max()),'pointwise_lower_positive':int((mapc.delta_pp-mapc.ci_half_pp>0).sum()),'map_cells':len(mapc),'max_dop_temporal_delta_pp':float(cs[cs.comparison=='DOP853 cap64 minus cap16'].delta_pp.abs().max()),'max_dop_spatial_delta_pp':float(cs[cs.comparison.str.startswith('DOP853 h35 minus h50')].delta_pp.abs().max()),'max_cutoff_delta_pp':float(pd.DataFrame(cts).delta_pp.abs().max()),'min_M3_agreement':float(mm[(mm.model==3)&(mm.event=='reconstructed')].agreement_all.min()),'max_M3_agreement':float(mm[(mm.model==3)&(mm.event=='reconstructed')].agreement_all.max())};Path('summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2));print('M3 DOP',mm[(mm.model==3)&(mm.event=='reconstructed')][['case','RF_retained','model_retained','unknown','agreement_all']].to_string(index=False))
