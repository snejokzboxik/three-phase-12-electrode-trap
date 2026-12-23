"""Generate six vector panels and a combined preview from the exported CSV."""
from three_phase_trap.retention_v20 import OUT,C
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,ScalarFormatter,NullFormatter
import numpy as np

def read(name):
    return pd.read_csv(OUT/(name+'.csv'))

s=read('survival')
a=read('accuracy')
v=read('validation')
c=read('contrasts')
colors=dict(zip(C['spectra'],['#27384f','#008880','#b67b12','#c13d52','#7051a7']))
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axs=plt.subplots(3,2,figsize=(11,11),layout='constrained')
A,B,Z,D,E,F=axs.flat
for ax in axs.flat:
    ax.grid(axis='y',color='#dde3e7',lw=.7)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(PercentFormatter(1,0))
    if ax in [A,B,Z]:
        ax.set_xlabel('m/q  (10³ u/e)')
        ax.set_ylabel('Удержание')
        if ax!=Z:
            ax.set_xscale('log')
            ax.set_xticks([25,50,100,200,400])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_ylim(0,1)
for j,(name,color) in enumerate(colors.items()):
    for mode,ax in [('A',A),('B',B),('A',Z)]:
        t=s[(s.name==name)&(s['mode']==mode)&(s['T']==5000)]
        if ax==Z:
            if name=='S44':
                continue
            t=t[t.M.between(125000,159000)]
        ax.plot(t.M/1000,t.S,color=color,label=name,lw=1.5,marker=['o','s','^','D','v'][j],ms=3,ls=['-','--',':','-','-.'][j])
        if ax==Z and name in ('R4','R44'):
            ax.fill_between(t.M/1000,t.lo,t.hi,color=color,alpha=.11)
    t=c[(c.name==name)&(c['mode']=='A')&(c['T']==5000)&(c.M1==50000)].iloc[0]
    D.errorbar(j,t.signed,yerr=t.hi-t.signed,fmt='o',capsize=4,color=color)
    t=a[(a.name==name)&(a['mode']=='A')&(a['T']==5000)]
    E.scatter(t.RF_covered,t.predicted,s=20,facecolors='none',edgecolors=color,label=name)
D.set_xticks(range(5),colors.keys())
D.set_ylim(0,.75)
D.set_ylabel('S(50 тыс.) − S(200 тыс.)')
E.plot([0,1],[0,1],lw=1,color='gray',ls='--')
E.xaxis.set_major_formatter(PercentFormatter(1,0))
E.set(xlabel='Полная RF, доступные старты',ylabel='Прогноз V19')
for ax in [A,B,Z]:
    ax.legend(ncol=3,frameon=False,fontsize=8,loc='lower left' if ax==B else 'best')
for name in ['R4','R44']:
    for T,ls in [(1000,'--'),(5000,'-')]:
        t=v[(v.name==name)&(v['T']==T)&(v.steps==256)].set_index('M')
        ns=[64,128,256,512,1024]
        F.plot(ns,[t.loc[50000,'S'+str(i)]-t.loc[200000,'S'+str(i)] for i in ns],ls=ls,color=colors[name],marker='o',ms=3,label=f'{name}, {T} RF')
F.set(xlabel='Число стартов',ylabel='Контраст 50 и 200 тыс.',xticks=ns,ylim=(.3,.72))
F.legend(ncol=2,frameon=False,fontsize=8)
for ax,title in zip(axs.flat,['A   Фиксированный пик 250 В','B   Согласованная интенсивность','C   Спад удержания при 250 В','D   Контраст и 95% интервал','E   Точность на 5000 периодах','F   Влияние ансамбля и времени']):
    ax.set_title(title,loc='left',weight='bold',pad=10)
fig.savefig(OUT/'figures.pdf')
fig.savefig(OUT/'figures.png',dpi=125)
