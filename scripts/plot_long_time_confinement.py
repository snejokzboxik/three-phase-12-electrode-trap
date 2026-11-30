"""Publication figures from the audited tables; no illustrative fake data."""
from pathlib import Path
import sys,json,csv,math
from dataclasses import replace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from analyze_long_time_confinement import BASE,OUT,models,new_rows,indicator,stats,repvalues
FIG=ROOT/'article/long_time_confinement/figures';FIG.mkdir(parents=True,exist_ok=True)
COL={'R':'#1672a5','S':'#d55e00','D':'#27864b'}
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})

def read(name):return list(csv.DictReader((OUT/name).open(encoding='utf-8')))
def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight');fig.savefig(FIG/(name+'.svg'),bbox_inches='tight');fig.savefig(FIG/(name+'.png'),bbox_inches='tight');plt.close(fig)
    svg=FIG/(name+'.svg');svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines())+'\n',encoding='utf-8')
def label(ax,s):ax.text(.01,1.04,s,transform=ax.transAxes,fontweight='bold')

def fig1():
    ms=models();fig=plt.figure(figsize=(7.15,2.15));gs=fig.add_gridspec(1,5,width_ratios=[1,1,1,.3,2.25],wspace=.4)
    for j,s in enumerate('RSD'):
        ax=fig.add_subplot(gs[j]);theta=np.arange(12)*np.pi/6
        colors=['#1672a5','#d55e00','#27864b'] if s=='R' else (['#1672a5','#d55e00','#d55e00'] if s=='S' else ['#1672a5','#d55e00'])
        letters=['A','B','C'] if s=='R' else (['1','−½','−½'] if s=='S' else ['+','−'])
        for k,angle in enumerate(theta):
            x,y=10*np.cos(angle),10*np.sin(angle);ax.add_patch(Circle((x,y),1.5,color=colors[k%len(colors)],alpha=.75));ax.text(x*1.01,y*1.01,letters[k%len(letters)],ha='center',va='center',fontsize=6,color='white')
        ax.add_patch(Circle((0,0),8,fill=False,ls='--',lw=.7,color='0.4'));ax.set(xlim=(-12,12),ylim=(-12,12),aspect='equal',title=s);ax.axis('off')
        if j==0:ax.plot([-4,4],[-12,-12],color='black',lw=1.5,clip_on=False);ax.text(0,-14,'8 mm',ha='center',fontsize=8)
    ax=fig.add_subplot(gs[4])
    for s in ['R','D']:
        m=ms[s][0];n=np.arange(49);amp=n*np.sqrt(abs(m.cosine)**2+abs(m.sine)**2);amp/=amp[4 if s=='R' else 6];sel=amp>1e-6
        ax.semilogy(n[sel],amp[sel],'o' if s=='R' else '^',label='R/S field shape' if s=='R' else 'D',color=COL[s],ms=4)
    ax.set(xlabel='Spatial order n',ylabel='Field amplitude / leading',xticks=[4,8,16,24,32,40,48],ylim=(1e-6,2));ax.legend(frameon=False,loc='upper right');ax.grid(alpha=.2)
    save(fig,'fig1_geometry_spectrum')

def psi(m,rho,theta):
    z=np.asarray(rho)*np.exp(1j*np.asarray(theta));dc=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(m.cosine));ds=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(m.sine))
    # Physical energy / e (q=+e), from M Omega^2 R^2 / e = U/kappa.
    return m.coupling**2/4*(abs(dc)**2+abs(ds)**2)*(250/models()['R'][0].coupling)

def fig2():
    ms=models();fig,aa=plt.subplots(2,2,figsize=(7.15,4.1),layout='constrained');theta=np.linspace(0,2*np.pi,721);rho=np.linspace(.01,1,250)
    for j,s in enumerate('RS'):
        m=ms[s][0];c=np.zeros(49,complex);v=c.copy();c[[4,8]]=m.cosine[[4,8]];v[[4,8]]=m.sine[[4,8]];two=replace(m,cosine=c,sine=v)
        ax=aa[0,j];ax.plot(theta*180/np.pi,psi(m,.9,theta),color=COL[s],label='Full N48');ax.plot(theta*180/np.pi,psi(two,.9,theta),'--',color='black',lw=1,label='n=4+8');ax.set(xlabel='Azimuth θ (degrees)',ylabel='Ψ (eV)',title=s+' at r=7.2 mm',xticks=[0,90,180,270,360]);ax.legend(frameon=False);label(ax,'a' if j==0 else 'b')
        ax=aa[1,j]
        for angle,style in [(0,'-'),(np.pi/4,'--')]:
            ax.plot(rho*8,psi(m,rho,angle),style,color=COL[s],label=f'Full, θ={round(angle*180/np.pi)}°')
            ax.plot(rho*8,psi(two,rho,angle),style,color='0.3',lw=.8,alpha=.8)
        ax.set(xlabel='Radius r (mm)',ylabel='Ψ (eV)',title=s+' radial profiles');ax.legend(frameon=False);label(ax,'c' if j==0 else 'd')
    save(fig,'fig2_potential_profiles')

def fig3():
    rows=read('ablation.csv');pairs=read('ablation_paired.csv');variants=['n4','n4n8','full','no8'];labels=['n=4','n=4+8','Full N48','Full − n=8'];fig,aa=plt.subplots(1,3,figsize=(7.15,2.6),gridspec_kw={'width_ratios':[1.3,1,1.1]},layout='constrained')
    for offset,s in [(-.09,'R'),(.09,'S')]:
        rr=[next(r for r in rows if r['scheme']==s and r['variant']==v) for v in variants];y=np.array([float(r['mean']) for r in rr])*100;err=np.array([float(r['ci_high'])-float(r['mean']) for r in rr])*100
        aa[0].errorbar(np.arange(4)+offset,y,yerr=err,fmt='o',color=COL[s],label=s,capsize=2,ms=4)
    aa[0].set(xticks=np.arange(4),xticklabels=labels,ylabel='Retained at 1000 RF (%)',ylim=(0,100));aa[0].tick_params(axis='x',rotation=28);aa[0].legend(frameon=False);label(aa[0],'a')
    y=np.array([float(r['mean']) for r in pairs])*100;err=np.array([float(r['ci_high'])-float(r['mean']) for r in pairs])*100
    aa[1].errorbar(np.arange(4),y,yerr=err,fmt='o',color='black',capsize=2,ms=4);aa[1].set(xticks=np.arange(4),xticklabels=labels,ylabel='Paired R − S (pp)',ylim=(0,75));aa[1].tick_params(axis='x',rotation=28);label(aa[1],'b')
    exits=read('ablation_exit_angles.csv');bins=np.linspace(0,360,25)
    for v,style in [('n4n8','-'),('full','--')]:
        angles=[float(r['angle_rad'])*180/np.pi%360 for r in exits if r['scheme']=='S' and r['variant']==v]
        hist,_=np.histogram(angles,bins);aa[2].stairs(hist/len(angles),bins,ls=style,color=COL['S'],label='n=4+8' if v=='n4n8' else 'Full')
    aa[2].set(xlabel='First-exit angle (degrees)',ylabel='Fraction of S exits / bin',xticks=[0,90,180,270,360]);aa[2].legend(frameon=False);label(aa[2],'c');save(fig,'fig3_ensemble_ablation')

def fig4():
    from review_confinement_controls import audit
    provenance=audit(verbose=False)
    rr=read('survival.csv');late=read('late_losses.csv');fig,aa=plt.subplots(1,3,figsize=(7.15,2.5),layout='constrained')
    for ax,ds,title in [(aa[0],'DOP853_matched','R/S matched; D local'),(aa[1],'archive_equal','Equal 250 V (archive)')]:
        for s in 'RSD':
            g=[r for r in rr if r['dataset']==ds and r['scheme']==s];N=np.array([int(r['N_RF']) for r in g]);y=np.array([float(r['mean']) for r in g])*100;lo=np.array([float(r['ci_low']) for r in g])*100;hi=np.array([float(r['ci_high']) for r in g])*100
            if s=='R':
                key='DOP853_R_retained' if ds=='DOP853_matched' else 'equal_archive_R_retained'
                assert [int(r['retained']) for r in g]==[r[key] for r in provenance['R_curve_comparison']]
            ax.errorbar(N,y,yerr=[y-lo,hi-y],fmt='o',ms=3,color=COL[s],label=s,capsize=2)
            # Lines are only guides across measured nested horizons.
            ax.plot(N,y,ls=':' if ds.startswith('archive') else '-',lw=.7,color=COL[s])
        ax.set(xscale='log',xlabel='Horizon N (RF periods)',ylabel='Survival S(N) (%)',ylim=(0,100));ax.set_title(title,fontsize=9,pad=14);ax.legend(frameon=False,ncol=3,loc='lower left');ax.grid(alpha=.15)
        ax.text(.5,.71,'D: 755.66 V' if ds=='DOP853_matched' else 'D: 250 V',transform=ax.transAxes,color=COL['D'],ha='center',fontsize=8)
    label(aa[0],'a');label(aa[1],'b')
    for j,ds in enumerate(['DOP853_matched','archive_equal']):
        g=[next(r for r in late if r['dataset']==ds and r['scheme']==s) for s in 'RSD'];y=np.array([float(r['conditional_loss']) for r in g])*100;lo=np.array([float(r['ci_low']) for r in g])*100;hi=np.array([float(r['ci_high']) for r in g])*100
        aa[2].errorbar(np.arange(3)+(j-.5)*.18,y,yerr=[y-lo,hi-y],fmt='o' if j==0 else 's',ms=4,capsize=2,label='Matched DOP853' if j==0 else 'Equal archive',color='black' if j==0 else '0.55')
    aa[2].set(xticks=[0,1,2],xticklabels=list('RSD'),ylabel='Loss after 1000 RF (%)',ylim=(0,23));aa[2].legend(frameon=False,fontsize=7,loc='upper center',bbox_to_anchor=(.5,1.23));label(aa[2],'c');save(fig,'fig4_survival')

def fig5():
    rows=new_rows('coupling',N=1000);table=[];fig,aa=plt.subplots(1,2,figsize=(7.15,2.5),layout='constrained')
    for s in 'RS':
        y=[]
        for scale in [.5,.75,1.,1.25,1.5]:
            g=[r for r in rows if r['scheme']==s and r['variant']==str(scale)];assert len(g)==256
            f=sum(indicator(r,1000) for r in g)/256;y.append(f*100);table.append(dict(scheme=s,kappa_scale=scale,n=256,retained=round(f*256)))
        aa[0].plot([.5,.75,1.,1.25,1.5],y,'o',color=COL[s],label=s)
    aa[0].set(xlabel='Common multiplier of κR and κS',ylabel='Retained at 1000 RF (%)',ylim=(0,100));aa[0].legend(frameon=False);label(aa[0],'a')
    old=list(csv.DictReader((ROOT/'outputs/article_control_study/v6/estimates.csv').open()))
    for s,k in zip('RSD','ABC'):
        g=[next(r for r in old if r['panel']==panel and r['kind']==k) for panel in ['phase0_subset','phase90','phase180','phase270']];y=np.array([float(r['mean']) for r in g])*100;err=np.array([float(r['half_width']) for r in g])*100
        aa[1].errorbar(np.array([0,90,180,270]),y,yerr=err,fmt='o',capsize=2,ms=4,color=COL[s],label=s)
    aa[1].set(xlabel='Initial RF phase (degrees)',ylabel='Retained at 1000 RF (%)',xticks=[0,90,180,270],ylim=(0,100));aa[1].legend(frameon=False,ncol=3);label(aa[1],'b');save(fig,'fig5_robustness')
    from analyze_long_time_confinement import writecsv
    writecsv('coupling.csv',table)

if __name__=='__main__':
    fig1();fig2();fig3();fig5()
    if (BASE/'matched_h50_cap16_N100000/completed.json').exists():fig4()
    print(FIG)
