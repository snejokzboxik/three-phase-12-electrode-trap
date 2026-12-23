"""Vector figures and PNG companions for the V21 report."""
from three_phase_trap.retention_v21 import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import ScalarFormatter,NullFormatter
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.titleweight':'bold','pdf.fonttype':42,'axes.labelcolor':'#25384b'})
def read(k):
    return pd.read_csv(D/(k+'.csv'))

colors = dict(zip([*LAM,'R44'],['#253856','#426cad','#14827f','#d18829','#bf3a4c','#7744a1']))
def panels(title):
    f,axes = plt.subplots(1,2,figsize=(11.4,4.45),layout='constrained')
    f.suptitle(title,fontsize=14,weight='bold',color='#253856')
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.65,color='#dce4eb')
    return f,axes

def export(f,name):
    f.savefig(D/(name+'.png'),dpi=155)
    f.savefig(D/(name+'.pdf'))
    book.savefig(f)
    plt.close(f)

def mass(a):
    a.set_xscale('log')
    a.set_xticks([25,50,100,200,400])
    a.xaxis.set_major_formatter(ScalarFormatter())
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel('m/q  (тыс. u/e)')

def draw():
    s = read('survival').query('T==5000')
    c = read('contrast').query('T==5000 and group=="primary"')
    l = read('lambda').query('T==5000')
    f,(a,b) = panels('01   Массовые кривые при 250 В и 100 кГц  ·  5000 периодов')
    for name,k in LAM.items():
        t = s[(s['case']=='base')&(s.name==name)].sort_values('M')
        for ax,y in [(a,t.S),(b,t.delta)]:
            ax.plot(t.M/1000,100*y,'o-',color=colors[name],ms=3.5,label=f'λ = {k:g}')
        if k==1:
            b.fill_between(t.M/1000,t.lo_delta*100,t.hi_delta*100,color=colors[name],alpha=.14)
    for ax in (a,b):
        mass(ax)
    a.set_ylabel('Удержание, %')
    b.set_ylabel('Изменение относительно R4, п.п.')
    a.legend(ncol=2,fontsize=9,frameon=False)
    b.set_title('Полоса 95% для λ = 1',fontsize=10)
    export(f,'01_mass')
    f,(a,b) = panels('02   Контраст для 50 и 200 тыс. u/e  ·  5000 периодов')
    for k,col,label in [('base','#bf3a4c','250 В'),('peak','#253856','Равный пик'),('rms','#14827f','Равное RMS')]:
        t = c[(c['case']==k)&c.name.isin(LAM)].set_index('name').loc[list(LAM)]
        ax = a if k=='base' else b
        ax.errorbar(l['lambda'],t.C*100,yerr=(t.hi-t.C)*100,fmt='o-',color=col,capsize=3,label=label)
        if k=='base':
            b.plot(l['lambda'],t.C*100,ls='--',color=col,label=label)
    for ax in [a,b]:
        ax.set(xlabel='λ',ylabel='S(50 тыс.) − S(200 тыс.), п.п.',xticks=list(LAM.values()))
        ax.legend(frameon=False,fontsize=9)
    export(f,'02_contrast')
    f,(a,b) = panels('03   Правое пересечение S = 50%  ·  парный бутстрэп')
    for ax,y,lo,hi,label in [(a,'right','lo','hi','m/q  (тыс. u/e)'),(b,'shift','lo_shift','hi_shift','Сдвиг от R4, тыс. u/e')]:
        ax.plot(l['lambda'],l[y]/1000,'o-',color='#253856')
        ax.fill_between(l['lambda'],l[lo]/1000,l[hi]/1000,color='#426cad',alpha=.2)
        ax.set(xlabel='λ',ylabel=label,xticks=list(LAM.values()))
    b.axhline(0,lw=.7,color='k')
    export(f,'03_crossing')
    for case,title,filename in [('random','Случайная фаза','04_phase'),('energy','Общая энергия','05_energy')]:
        f,(a,b) = panels(('04   Начальная RF-фаза' if case=='random' else '05   Начальная поперечная энергия')+'  ·  5000 периодов')
        for j,name in enumerate(TRIO):
            col=colors[name]
            for k,style in [('base','--'),(case,'-')]:
                t=s[(s['case']==k)&(s.name==name)&s.M.isin(KEYS)].sort_values('M')
                y = t.S
                if case=='random' and k=='base':
                    y = np.array([(get('base',name,m,256)[:,0]<0).mean() for m in t.M])
                a.plot(t.M/1000,100*y,ls=style,marker='o',ms=3,color=col,label=name if k==case else None)
            if case=='random':
                t=c[(c.name==name)&c['case'].isin([f'p{i}' for i in range(8)])].sort_values('case')
                b.plot(np.arange(8),t.C*100,'o-',color=col,label=name)
            else:
                t=s[(s.name==name)&(s['case']==case)].sort_values('M')
                b.errorbar(np.arange(4)+.08*(j-1),t.delta*100,yerr=(t.hi_delta-t.delta)*100,fmt='o',capsize=4,color=col,label=name)
        a.set(xlabel='m/q  (тыс. u/e)',ylabel='Удержание, %',xticks=[50,100,141,200])
        a.set_title(title+'  /  пунктир — V20',fontsize=10)
        if case=='random':
            b.set(xlabel='Фаза в единицах π/4',ylabel='Контраст, п.п.',xticks=np.arange(8))
        else:
            b.set(xlabel='m/q  (тыс. u/e)',ylabel='Изменение от R4, п.п.',xticks=range(4),xticklabels=['50','100','141','200'])
        a.legend(frameon=False,fontsize=9)
        export(f,filename)
    f,(a,b) = panels('06   Вклад восьмой гармоники  ·  λ = 1')
    r=np.linspace(0,1,256)
    a.plot(r,r**3,label='|E₄|',color=colors['R4'])
    a.plot(r,BETA*r**7,label='|E₈|',color=colors['R8'])
    a.plot(r,BETA*r**4,'--',label='|E₈| / |E₄|',color='#14827f')
    a.set(xlabel='r/R',ylabel='Поле в единицах |E₄(R)| или отношение')
    a.legend(frameon=False)
    v=np.linspace(-1,1,401)
    z=v[None,:]+1j*v[:,None]
    e=abs(z**3-BETA*z**7)
    e[abs(z)>1]=np.nan
    b.grid(False)
    im=b.imshow(e,extent=[-1,1,-1,1],origin='lower',cmap='viridis')
    b.set(xlabel='x/R',ylabel='y/R',title='|E| / |E₄(R)| при τ = 0')
    f.colorbar(im,ax=b,shrink=.9)
    export(f,'06_field')
    f,axes=panels('07   Изменившиеся исходы при R4 → R8  ·  1024 старта')
    for ax,m in zip(axes,[50000,200000]):
        delta=(get('base','R8',m,1024)[:,0]<0).astype(int)-(get('base','R4',m,1024)[:,0]<0).astype(int)
        for value,col,label,size in [(0,'#d9dfe4','Без изменения',4),(1,'#008573','Удержан только R8',22),(-1,'#c6424e','Удержан только R4',22)]:
            z=X[delta==value,0]
            ax.scatter(z.real,z.imag,s=size,c=col,label=label,lw=0)
        ax.add_patch(plt.Circle((0,0),.8,color='gray',ls='--',fill=False,lw=.8))
        ax.set(xlabel='x₀/R',ylabel='y₀/R',aspect='equal',title=f'{int(m/1000)} тыс. u/e')
        ax.grid(False)
    axes[1].legend(bbox_to_anchor=(1,.5),loc='center left',frameon=False,fontsize=9)
    export(f,'07_space')

if __name__=='__main__':
    with PdfPages(D/'figures.pdf') as book:
        draw()

