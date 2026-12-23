"""Static spectral audit only. Inputs are archived h50 quadratures and paired outcomes."""
from theory_sources import base,cache
import json
import numpy as np
import pandas as pd
from scipy.constants import elementary_charge as e,atomic_mass as u
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from three_phase_trap.retention_v21 import D as v21
out=base/'outputs/unified_retention_theory_audit'
figs=out/'figures'
figs.mkdir(exist_ok=True)
R=.008
M=1e5*u
omega=2*np.pi*1e5
K=e/(2*M*omega**2*R**2) # energy in eV when coefficients are volts
pr=json.loads((cache/'outputs/article_control_study/v6/protocol.json').read_text())
specs={s['kind']:s for s in pr['specs'].values() if s['mesh_um']==50 and s['phase_deg']==0 and s['comparison_radius_m']==.004}
def amplitudes(name,cut):
    s=specs[name]
    k=np.arange(len(s['sine']))
    def quad(x):
        a,b=np.array(s[x]).T
        return (a+1j*b)*s['voltage_V']
    c,h=quad('cosine'),quad('sine')
    mask=(k>0)&(k<=cut)
    return k[mask],np.column_stack(((c+1j*h)/2,(c-1j*h)/2))[mask]*k[mask,None]

def fourier(k,p,r):
    U=np.zeros((len(r),max(k)),complex)
    for j,(a,b) in enumerate(p):
        if a==0 and b==0: continue
        for i in range(j+1):
            U[:,k[j]-k[i]]+=K*np.vdot(p[i],p[j])*r**(k[i]+k[j]-2)
    return U

def analyze(label,k,p,n=1536,nr=1001):
    r=np.linspace(0,1,nr)
    F=fourier(k,p,r)
    val=np.fft.irfft(F,n=n,axis=1)*n
    sd=np.sqrt(2*np.sum(abs(F[:,1:])**2,axis=1))
    np.testing.assert_allclose(sd,val.std(axis=1),atol=1e-10)
    low=val.min(axis=1)
    high=val.max(axis=1)
    mean=F[:,0].real
    offset=mean[0]
    lower=low.max()-offset
    upper=val.max(axis=0).min()-offset
    deriv=fourier(k,p,np.array([1+1e-6,1-1e-6]))
    slopes=np.fft.irfft((deriv[0]-deriv[1])/(2e-6*8),n=n)*n
    row=[label,mean[-1],sd[-1],sd[-1]/mean[-1],low[-1]-offset,high[-1]-offset,slopes.min(),slopes.mean(),slopes.max(),lower,upper,r[low.argmax()]]
    return row,pd.DataFrame(dict(field=label,rho=r,mean=mean,sd=sd,D=np.divide(sd,mean,out=np.full_like(sd,np.nan),where=mean>0),minimum=low,maximum=high)),F[-1]

def main():
    rows=[];profiles=[];modes=[];errors=[];refine=[]
    cases=[('R4','idealA',4),('S4','idealB',4),('R48','A',8),('S48','B',8),('Rfull','A',48),('Sfull','B',48),('D6','idealC',6),('Dfull','C',48)]
    for label,s,limit in cases:
        k,p=amplitudes(s,limit)
        if limit==8:
            p[~np.isin(k,[4,8])]=0
        row,profile,F=analyze(label,k,p)
        fine,_,_=analyze(label,k,p,3072,2001)
        refine.append([label,*np.subtract(fine[1:],row[1:])[[3,4,8,9]]])
        rows.append(row)
        profiles.append(profile)
        for j,z in enumerate(F):
            modes.append([label,j,z.real,z.imag])
        # Direct Cartesian quadrature average at random points, independent of FFT.
        rng=np.random.default_rng(7430)
        r=rng.uniform(.8,1,80)
        theta=rng.uniform(0,2*np.pi,len(r))
        z=r*np.exp(1j*theta)
        spec=specs[s]
        c,h=[np.array(spec[q])[:limit+1]@np.array([1,1j])*spec['voltage_V'] for q in ['cosine','sine']]
        if limit==8:
            c[1:4]=h[1:4]=c[5:8]=h[5:8]=0
        energies=[]
        for t in np.arange(16)*np.pi/8:
            grad=np.polynomial.polynomial.polyval(z,np.polynomial.polynomial.polyder(c*np.cos(t)+h*np.sin(t)))
            energies.append(K*abs(grad)**2)
        f=fourier(k,p,r)
        calc=2*(f*np.exp(1j*theta[:,None]*np.arange(f.shape[1]))).sum(1).real-f[:,0].real
        err=np.max(abs(calc-np.mean(energies,axis=0)))
        assert err<1e-10
        errors.append([label,err])
    table=pd.DataFrame(rows,columns='field mean sd D Bmin Bmax slope_min slope_mean slope_max path_lower_grid path_upper_grid rho_maxmin'.split())
    table.to_csv(out/'edge.csv',index=False)
    pd.DataFrame(errors,columns=['field','max_abs_eV']).to_csv(out/'quadrature_check.csv',index=False)
    pd.DataFrame(refine,columns='field Bmin_delta Bmax_delta lower_delta upper_delta'.split()).to_csv(out/'grid_check.csv',index=False)
    pd.DataFrame(modes,columns='field ell re im'.split()).to_csv(out/'angular.csv',index=False)
    profiles=pd.concat(profiles)
    profiles.to_csv(out/'profiles.csv',index=False)
    print(table.round(6).to_string(index=False))
    draw(table,profiles)

def draw(table,profiles):
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'pdf.fonttype':42})
    navy,red,teal,gold='#203958','#b53b45','#007c76','#bb7212'
    def panels(title):
        f,axes=plt.subplots(1,2,figsize=(11.2,4.25),layout='constrained')
        f.suptitle(title,weight='bold',fontsize=14,color=navy)
        for a in axes:
            a.grid(axis='y',color='#dae1e6',lw=.65)
            a.set_axisbelow(True)
        return f,axes
    def save(f,name):
        for ext in ['pdf','svg','png']:
            f.savefig(figs/(name+'.'+ext),dpi=175)
        pdf.savefig(f)
        plt.close(f)
    with PdfPages(figs/'atlas.pdf') as pdf:
        f,(a,b)=panels('01    Направление вращения и относительная фаза')
        t=np.linspace(0,2*np.pi,721)
        beta=.65891869550854
        for delta,col,ls in [(0,red,'-'),(90,teal,'--'),(180,navy,':')]:
            a.plot(np.degrees(t),1+beta**2+2*beta*np.cos(np.radians(delta))*np.cos(4*t),ls,color=col,label=f'S, δ = {delta}°')
        a.set(xlabel='Азимут, градусы',ylabel='U / U₄ на апертуре',xticks=np.arange(0,361,90))
        a.legend(frameon=False,fontsize=8,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.13))
        for label,col,ls in [('R4',navy,':'),('R48',teal,'-'),('S48',red,'-'),('Sfull',gold,'--')]:
            p=profiles[(profiles.field==label)&(profiles.rho>=.7)]
            b.plot(p.rho,p.minimum,ls,color=col,label={'R48':'R 4+8','S48':'S 4+8'}.get(label,label))
        b.set(xlabel='r/R',ylabel='Угловой минимум U, эВ')
        b.legend(frameon=False)
        save(f,'01_polarization')
        f,(a,b)=panels('02    Остаточная неоднородность поля h50')
        for label,col,ls in [('Rfull',teal,'-'),('Sfull',red,'-'),('Dfull',navy,'-'),('S48',gold,'--')]:
            p=profiles[(profiles.field==label)&(profiles.rho>=.8)]
            for ax,y in [(a,p.D*100),(b,p.sd)]:
                ax.plot(p.rho,y,ls,color=col,label='S 4+8' if label=='S48' else label)
                ax.set(xlabel='r/R',yscale='log')
        a.set_ylabel('Относительная неоднородность D, %')
        b.set_ylabel('Угловое стандартное отклонение, эВ')
        a.legend(frameon=False,ncol=2,fontsize=9)
        save(f,'02_edge')
        f,(a,b)=panels('03    Изменение поля и конечное удержание')
        for j,(key,x,y) in enumerate([('R',817,888),('S',731,239),('D',623,615)]):
            a.plot([0,1],100*np.array([x,y])/1024,'o-',color=[teal,red,navy][j],label=key)
        a.set(xticks=[0,1],xticklabels=['Ведущий порядок','Поле N48'],ylabel='Удержание, %',title='Этап 6, 1000 периодов',xlim=(-.2,1.2),ylim=(0,100))
        a.legend(frameon=False,ncol=3,loc='lower left')
        t=pd.read_csv(v21/'normalization.csv').query('n==1024')
        for j,case in enumerate(['base','rms','peak']):
            row=t[t['case']==case].iloc[0]
            b.errorbar(j,100*row.delta,yerr=100*(row.hi_delta-row.delta),fmt='o',color=[red,navy,teal][j],capsize=5)
        b.axhline(0,color='grey',lw=.8)
        b.set(xticks=range(3),xticklabels=['250 В','Равный RMS','Равный пик'],xlim=(-.5,2.5),ylabel='Изменение контраста R8 − R4, п.п.',title='V21, 5000 периодов')
        save(f,'03_evidence')
        f,(a,b)=panels('04    Селективность и пределы прогноза при 250 В')
        s=pd.read_csv(v21/'survival.csv').query('T==5000 and case=="base"')
        u=pd.read_csv(out/'transfer.csv').query('case=="base"')
        for name,col in [('R4',navy),('L50',gold),('R8',teal)]:
            for ax,df,key,scale in [(a,s,'S',100),(b,u,'bias_pp',1)]:
                q=df[df.name==name].sort_values('M')
                ax.plot(q.M/1000,q[key]*scale,'o-',color=col,ms=3,label=name)
                ax.set(xscale='log',xlabel='m/q, тыс. u/e',xticks=[25,50,100,200,400],xticklabels=['25','50','100','200','400'])
                ax.xaxis.set_minor_formatter(plt.NullFormatter())
        a.set_ylabel('Удержание RF за 5000 периодов, %')
        b.set_ylabel('Прогноз минус RF, п.п.')
        a.legend(frameon=False)
        save(f,'04_mass')
if __name__=='__main__': main()

