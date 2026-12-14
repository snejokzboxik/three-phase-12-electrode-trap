from pathlib import Path
import numpy as np,pandas as pd
from scipy.integrate import quad
from scipy.stats import t
from functools import lru_cache
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
R=Path(__file__).resolve().parents[1]; D=R/'data'; F=R/'figures'; F.mkdir(exist_ok=True)
PAIRS=[(2,3),(2,4),(3,6),(4,8),(4,12),(6,12)]; SCALES=[.5,1,2]; G=4*.541339569943*.009546882869; RI=.9375; N=512; starts=np.loadtxt(D/'starts.txt'); assert starts.shape==(512,4)
x,y,u,w=starts.T; r2=x*x+y*y;r=np.sqrt(r2); vr=(x*u+y*w)/r; vt=(x*w-y*u)/r; kinetic=vr**2+(1-r2)*vt**2

def name(p,n,s,b): return f'{p}_{(3 if p==2 else 8 if p==4 else n) if b==0 else n}_{s}_{b}.csv'
@lru_cache(None)
def read(folder,p,n,s,b):
    fn=D/folder/name(p,n,s,b); a=pd.read_csv(fn); assert len(a)==N and np.array_equal(a.id,np.arange(N)); assert a.status.isin([0,1,2,3]).all(); assert a.exit_rf.between(0,1000).all(); assert (a.loc[a.status==1,'exit_rf']==1000).all();return a

def ci(a):
    z=np.asarray(a,dtype=float).reshape(4,128).mean(axis=1)*100;m=z.mean();h=t.ppf(.975,3)*z.std(ddof=1)/2;return m,m-h,m+h

def angular(r,d):
    if d>=1:return 1.
    if d<=0:return 0.
    if d<=1-r*r:return d/np.sqrt(1-r*r)
    theta=np.arcsin(np.sqrt(np.clip((1-d)/(r*r),0,1)))
    return 2/np.pi*(d/np.sqrt(1-r*r)*np.arctan(np.sqrt(1-r*r)*np.tan(theta))+np.pi/2-theta)
@lru_cache(None)
def exact(p,n,b,wall):
    B=b/10; scale=1+B*B if wall else 1
    f=lambda r: 2*r/RI**2*angular(r,(1-r**(2*p-2)+B*B*(1-r**(2*n-2)))/scale)
    a,err=quad(f,0,RI,epsabs=2e-10,epsrel=2e-10,limit=250);return a*100,err*100

def table(wall=False):
    folder='wall128' if wall else 'rf128'; low='wall64' if wall else 'rf64'; rows=[]; rep=[]
    for p,n in ([(4,8),(4,12)] if wall else PAIRS):
      for s,gscale in enumerate(SCALES):
       for b in range(16):
        a=read(folder,p,n,s,b);base=read(folder,p,n,s,0);prev=read(low,p,n,s,b);old=read(low,p,n,s,0)
        status=a.status.to_numpy(); ok=status==1; ok0=base.status.to_numpy()==1; diff=ok.astype(int)-ok0.astype(int); prevok=prev.status.to_numpy()==1; prevdiff=prevok.astype(int)-(old.status.to_numpy()==1).astype(int)
        B=b/10; g=G*gscale/(np.sqrt(1+B*B) if wall else 1); norm=1+B*B if wall else 1
        margin=(1-r**(2*p-2)+B*B*(1-r**(2*n-2)))/norm-kinetic; blocked=margin>0; baseblock=(1-r**(2*p-2)-kinetic)>0
        assert np.all(blocked|~baseblock), 'monotonic inclusion failed'
        av,err=exact(p,n,b,wall);av0,_=exact(p,n,0,wall); v,lo,hi=ci(ok);delta,dlo,dhi=ci(diff); db,dblo,dbhi=ci(blocked.astype(int)-baseblock.astype(int))
        for k in range(4):rep.append(dict(p=p,n=n,scale=gscale,beta=B,replicate=k,kept=int(ok[k*128:(k+1)*128].sum()),baseline=int(ok0[k*128:(k+1)*128].sum()),delta_pp=100*diff[k*128:(k+1)*128].mean()))
        rows.append(dict(p=p,n=n,scale=gscale,beta=B,g_p=g,chi_max=g*((p-1)+B*(n-1)),retention=v,ci_low=lo,ci_high=hi,baseline=100*ok0.mean(),delta_pp=delta,delta_ci_low=dlo,delta_ci_high=dhi,protected_quad=av,protected_quad_error_pp=err,delta_protected_quad=av-av0,protected_sample=100*blocked.mean(),delta_protected_sample=db,delta_protected_ci_low=dblo,delta_protected_ci_high=dbhi,protected_but_exit=int((blocked&~ok).sum()),accessible_but_survive=int((~blocked&ok).sum()),rescued=int((ok&~ok0).sum()),lost=int((~ok&ok0).sum()),initial_outside=int((status==2).sum()),errors=int((status==3).sum()),delta64_pp=100*prevdiff.mean(),retention64=100*prevok.mean(),net128_64_pp=100*(ok.mean()-prevok.mean()),delta128_64_pp=delta-100*prevdiff.mean(),fate_disagree64=int((prevok!=ok).sum())))
    out=pd.DataFrame(rows);out.to_csv(D/('wall_summary.csv' if wall else 'scan_summary.csv'),index=False);pd.DataFrame(rep).to_csv(D/('wall_replicates.csv' if wall else 'replicates.csv'),index=False);return out

a=table(); wall=table(True) if (D/'done_wall').exists() else None
opt=[]
for (p,n,s),z in a.groupby(['p','n','scale'],sort=True):
    z=z.sort_values('beta'); maxv=z.retention.max(); top=z[z.retention==maxv]; best=top.iloc[0]; near=z[z.retention>=maxv-1];
    opt.append(dict(p=p,n=n,scale=s,beta_best=best.beta,beta_all_ties=';'.join(map(str,top.beta)),retention_best=maxv,baseline=best.baseline,delta_best_pp=best.delta_pp,delta_ci_low=best.delta_ci_low,delta_ci_high=best.delta_ci_high,near1pp_min=near.beta.min(),near1pp_max=near.beta.max(),boundary_upper=bool((top.beta==1.5).any()),chi_best=best.chi_max,retention_beta15=z.iloc[-1].retention,delta_beta15=z.iloc[-1].delta_pp))
opt=pd.DataFrame(opt);opt.to_csv(D/'optima.csv',index=False)
# test one global chi cutoff as a heuristic, not a proof. Fit on five pairs, test on held-out pair (3 scales).
curves={key:z.sort_values('beta').reset_index(drop=True) for key,z in a.groupby(['p','n','scale'])}
cs=np.arange(.01,1.501,.001)
def select(z,c):
    feasible=np.where(z.chi_max.to_numpy()<=c+1e-14)[0];return int(feasible[-1]) if len(feasible) else 0
def regret(z,k):return float(z.retention.max()-z.retention.iloc[k])
cv=[]
for p,n in PAIRS:
    train=[z for (q,m,s),z in curves.items() if (q,m)!=(p,n)]; loss=np.array([np.mean([regret(z,select(z,c)) for z in train]) for c in cs]); c=cs[np.argmin(loss)]
    for s in SCALES:
        z=curves[p,n,s]; k=select(z,c); cv.append(dict(p=p,n=n,scale=s,chi_fit_train=c,beta_pred=z.beta.iloc[k],regret_pp=regret(z,k),regret_beta07=regret(z,7),regret_beta15=regret(z,15),regret_beta0=regret(z,0),train_mean_regret_pp=loss.min()))
cv=pd.DataFrame(cv);cv.to_csv(D/'chi_leave_pair_out.csv',index=False)
# convergence with independent fixed-step DOP853 tableau
ref=[]
for fn in sorted((D/'dop64').glob('*.csv')):
    p,n,s,b=map(int,fn.stem.split('_'));rr=read('dop64',p,n,s,b);aa=read('rf128',p,n,s,b);r_ok=rr.status.to_numpy()==1;a_ok=aa.status.to_numpy()==1
    ref.append(dict(p=p,n=n,scale=SCALES[s],beta=b/10,retention_dop64=100*r_ok.mean(),retention_y128=100*a_ok.mean(),net_pp=100*(r_ok.mean()-a_ok.mean()),disagreements=int((r_ok!=a_ok).sum()),errors=int((rr.status==3).sum())))
ref=pd.DataFrame(ref);ref.to_csv(D/'independent_integrator_check.csv',index=False)
# plots
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':10,'axes.titlesize':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':240,'axes.grid':False,'xtick.direction':'out','ytick.direction':'out'})
colors=['#0072B2','#009E73','#D55E00']; markers=['o','s','^']
def save(fig,name):
    for ext in ('pdf','png','svg'):fig.savefig(F/f'{name}.{ext}',bbox_inches='tight',pad_inches=.08)
    plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(10,6.1),sharex=True,sharey=True,layout='constrained')
for i,((p,n),ax) in enumerate(zip(PAIRS,axs.flat)):
    ax.axhline(0,color='.45',lw=.8);ax.grid(axis='y',color='.92',lw=.65)
    for j,s in enumerate(SCALES):
        z=curves[p,n,s];ax.plot(z.beta,z.delta_pp,color=colors[j],marker=markers[j],ms=3,lw=1.5,label=f'$g_p/g_{{ref}}={s:g}$');ax.fill_between(z.beta,z.delta_ci_low,z.delta_ci_high,color=colors[j],alpha=.09,linewidth=0)
    ax.set_title(f'({chr(97+i)})  $(p,n)=({p},{n})$',loc='left');ax.set_xlim(0,1.5);ax.set_xticks([0,.5,1,1.5]);ax.set_ylim(-45,40)
    if i%3==0:ax.set_ylabel('RF retention change (pp)')
    if i>=3:ax.set_xlabel(r'Field ratio $\beta$')
fig.legend(handles=[Line2D([0],[0],color=c,marker=m,label=f'$g_p/g_{{ref}}={s:g}$',ms=4) for c,m,s in zip(colors,markers,SCALES)],loc='outside upper center',ncols=3,frameon=False)
save(fig,'Fig01_RF_amplitude_scan')
# heatmap all requested 18x16. no interpolation
mat=np.array([curves[p,n,s].delta_pp.to_numpy() for p,n in PAIRS for s in SCALES]);fig,ax=plt.subplots(figsize=(9.2,6.3),layout='constrained');im=ax.imshow(mat,aspect='auto',cmap='RdBu',norm=TwoSlopeNorm(vmin=-45,vcenter=0,vmax=45),interpolation='nearest');ax.set_xticks(range(16),[f'{b/10:.1f}' for b in range(16)]);ax.set_yticks(range(18),[f'({p},{n})  ×{s:g}' for p,n in PAIRS for s in SCALES]);ax.set_xlabel(r'Field ratio $\beta$');ax.set_ylabel('Orders and leading-field scale');
for k in range(1,6):ax.axhline(3*k-.5,color='white',lw=2)
for i,row in enumerate(mat):
    idx=np.where(row==row.max())[0];ax.scatter(idx,np.full(len(idx),i),marker='s',s=30,facecolors='none',edgecolors='#202020',linewidths=.8)
fig.colorbar(im,ax=ax,label='RF retention change (pp)',shrink=.91);save(fig,'Fig02_gain_map')
# chi scatter and theory comparison
fig,axs=plt.subplots(1,2,figsize=(9.5,4),layout='constrained');q=a[a.beta>0]
for j,s in enumerate(SCALES):
    z=q[q.scale==s];axs[0].scatter(z.chi_max,z.delta_pp,s=17,c=colors[j],marker=markers[j],alpha=.78,label=f'×{s:g}');axs[1].scatter(z.delta_protected_quad,z.delta_pp,s=17,c=colors[j],marker=markers[j],alpha=.78)
for ax in axs:ax.axhline(0,color='.4',lw=.8);ax.grid(color='.93',lw=.6)
axs[0].set(xlabel=r'Aperture gradient parameter $\chi_{\max}$',ylabel='RF retention change (pp)',title='(a) Gradient indicator');axs[0].legend(frameon=False,title='Leading scale');axs[1].plot([0,40],[0,40],ls='--',color='.45',lw=1);axs[1].set(xlabel='Averaged protected-fraction change (pp)',ylabel='RF retention change (pp)',title='(b) Averaged vs full RF');save(fig,'Fig03_theory_limits')
# key pairs and normalized-wall control
if wall is not None:
 fig,axs=plt.subplots(2,3,figsize=(10,6.2),sharex=True,sharey=True,layout='constrained')
 for i,(p,n) in enumerate([(4,8),(4,12)]):
  for j,s in enumerate(SCALES):
   ax=axs[i,j]; z=curves[p,n,s]; wv=wall[(wall.p==p)&(wall.n==n)&(wall.scale==s)].sort_values('beta');ax.plot(z.beta,z.delta_pp,color='#0072B2',marker='o',ms=3,lw=1.5,label='Fixed leading field');ax.plot(wv.beta,wv.delta_pp,color='#D55E00',marker='s',ms=3,lw=1.5,label='Fixed wall energy');ax.plot(z.beta,z.delta_protected_quad,color='#0072B2',ls='--',lw=1.1,label='Averaged, fixed leading');ax.plot(wv.beta,wv.delta_protected_quad,color='#D55E00',ls='--',lw=1.1,label='Averaged, fixed wall');ax.axhline(0,color='.5',lw=.8);ax.grid(axis='y',color='.93');ax.set_title(f'({chr(97+3*i+j)}) ({p},{n}), ×{s:g}',loc='left');ax.set_xticks([0,.5,1,1.5]);
   if j==0:ax.set_ylabel('Change (pp)')
   if i==1:ax.set_xlabel(r'Field ratio $\beta$')
 fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncols=2,frameon=False);save(fig,'Fig04_fixed_wall_control')
# convergence
fig,axs=plt.subplots(1,2,figsize=(9.3,3.8),layout='constrained'); unique=a[~((a.beta==0)&(((a.p==2)&(a.n==4))|((a.p==4)&(a.n==12))))];
for j,s in enumerate(SCALES):
    z=unique[unique.scale==s];axs[0].scatter(z.chi_max,z.net128_64_pp,c=colors[j],s=15,marker=markers[j],alpha=.7,label=f'×{s:g}')
    z=ref[ref.scale==s];axs[1].scatter(z.retention_y128,z.retention_dop64,c=colors[j],s=24,marker=markers[j],alpha=.8)
axs[0].axhline(0,color='.4');axs[0].axhline(1,color='.6',ls='--',lw=.8);axs[0].axhline(-1,color='.6',ls='--',lw=.8);axs[0].set(xlabel=r'$\chi_{\max}$',ylabel='Y128 − Y64 (pp)',title='(a) Step refinement, all unique cells');axs[0].legend(frameon=False);axs[1].plot([20,100],[20,100],color='.5',ls='--',lw=1);axs[1].set(xlabel='Yoshida 128 retention (%)',ylabel='DOP853 tableau 64 retention (%)',title='(b) Independent stepping control');save(fig,'Fig05_numerical_validation')
print('gref',G,'rows',len(a),'errors',a.errors.sum(),'wall',None if wall is None else len(wall)); print(opt.to_string(index=False)); print('unique',len(unique),'max step diff',unique.net128_64_pp.abs().max(),'max delta diff',unique.delta128_64_pp.abs().max(),'cells step>1',int((unique.net128_64_pp.abs()>1).sum()));print('ref',len(ref),'max',ref.net_pp.abs().max(),'over1',int((ref.net_pp.abs()>1).sum()),'max discord',ref.disagreements.max());print('cv',cv[['regret_pp','regret_beta07','regret_beta15','regret_beta0']].mean().to_dict());print('CV fit',cv.groupby(['p','n']).chi_fit_train.first().to_dict());print('positive chi max',q[q.delta_ci_low>0].chi_max.max(),'negative chi min',q[q.delta_ci_high<0].chi_max.min());print('negative sign cells',int((q.delta_pp<0).sum()),'negative CI',int((q.delta_ci_high<0).sum()),'positive CI',int((q.delta_ci_low>0).sum()));print('max chi',q.chi_max.max());
if wall is not None:
 print('wall optima');print(wall.loc[wall.groupby(['p','n','scale']).retention.idxmax(),['p','n','scale','beta','delta_pp','retention','delta_protected_quad']].to_string(index=False));print('wall negative',int((wall.delta_ci_high<0).sum()),'stepmax',wall.net128_64_pp.abs().max())
