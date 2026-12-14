from pathlib import Path
import numpy as np,pandas as pd,matplotlib as mpl,sys,json
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
out=Path(__file__).resolve().parent
repo=out.parents[1]
sys.path.insert(0,str(repo/'src'))
from three_phase_trap.refined_averaging import gradient_variation_bound,values
base=repo/'outputs/pra_counterrotating_multipoles/external_v6_v10/raw/V10_general'
spec=json.loads((base/'protocol.json').read_text())['rows']
p=pd.read_csv(out/'conditions.csv')
h=p[p.dataset.isin(['v10_holdout','mixed_external'])]
r=h[h.field<80];n=h[h.field>=80]
u=p[p.dataset=='new_fields_5000'];u1=p[p.dataset=='new_fields_1000']
w=p[p.dataset.isin(['new_leading','new_mixed'])]
s=p[p.dataset=='v17_long']
assert [len(x) for x in [h,r,n,u,w,s]]==[130,80,50,12,16,8]
assert w.field.nunique()==16 and (w['T']==5000).all()
navy='#183551';blue='#246799';teal='#008577';red='#bd4c23';gray='#62758A'
mpl.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#98a9b5','axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'text.color':navy,'axes.titleweight':'bold','axes.titlesize':11,'axes.titlepad':9,'axes.axisbelow':True,'grid.color':'#dce4ea','grid.linewidth':.6,'legend.frameon':False,'legend.fontsize':9,'pdf.fonttype':42,'axes.formatter.use_locale':False})
def fig(k=2,y=3,x=7.6,**kw):return plt.subplots(1,k,figsize=(x,y),layout='constrained',**kw)
def end(name):
 plt.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.05,dpi=330)
 plt.close()
f,axes=fig(y=3.55)
for ax,k,groups in zip(axes,['1 000 периодов','5 000 периодов'],[[(r,'Центральные, 80',blue,'o'),(n,'Нецентральные, 50',red,'^')],[(u,'Центральные, 12',blue,'o'),(w,'Нецентральные, 16',red,'^'),(s,'Сложные режимы, 8',teal,'s')]]):
 ax.plot([0,100],[0,100],color=gray,lw=1,ls='--')
 for b,label,col,m in groups:ax.scatter(b.RF,b.pred,s=25,marker=m,color=col,ec='white',lw=.45,label=label,alpha=.87)
 ax.set(xlim=(-2,102),ylim=(-2,102),xlabel='Удержание по RF, %',title=k)
 ax.legend(loc='lower right',handletextpad=.2,borderpad=.05);ax.grid()
axes[0].set_ylabel('Прогноз, %')
end('01_retention')
f,axes=fig(3,2.85,8.0)
sp=spec[104];t=sp['terms'];x=np.linspace(-1,1,451);z=x[None,:]+1j*x[:,None]
a,b,da,db=values(t,z)
mu=abs(a)+abs(b);chi=abs(da)+abs(db);D=gradient_variation_bound(t,z)
for ax,A,title in zip(axes,[.5*(abs(a)**2+abs(b)**2)/sp['g']**2,mu.copy(),chi+.5*D],['Псевдопотенциал U/g²','Амплитуда μ','Индикатор χ + 0,5D']):
 A[abs(z)>1]=np.nan
 im=ax.imshow(A,origin='lower',extent=(-1,1,-1,1),cmap='viridis')
 ax.add_patch(Circle((0,0),1,fill=False,color=navy,lw=.8))
 ax.set_title(title,fontsize=10)
 ax.axis('off')
 cb=f.colorbar(im,ax=ax,orientation='horizontal',pad=.035,aspect=21,shrink=.86)
 cb.ax.tick_params(labelsize=8)
axes[1].contour(x,x,abs(z)+mu,[1],colors='white',linewidths=1.5)
axes[2].contour(x,x,chi+.5*D,[.27],colors='white',linewidths=1.5)
axes[2].contour(x,x,np.maximum(abs(z)+mu-1,chi+.5*D-.27),[0],colors='#ff994a',linewidths=1.3,linestyles='--')
print('mu limit',np.max(mu[abs(z)<=1]),'grad',np.max((chi+.5*D)[abs(z)<=1]))
end('02_domain')
f,ax=fig(1,3.05,8)
for i,(b,label) in enumerate([(r.query('field<64 and field%2==0'),'Пары, слабее'),(r.query('field<64 and field%2==1'),'Пары, сильнее'),(r.query('field>=64'),'Одна гармоника'),(n.query('field<100'),'3–5 гармоник'),(n.query('100<=field<106'),'Спектры FEM'),(n.query('field>=106'),'Обе спиральности')]):
 xx=b.error.to_numpy()
 ax.scatter(xx,i+.12*np.sin(np.arange(len(xx))*2.4),color=np.where(abs(xx)>5,red,blue),s=25,alpha=.77,edgecolor='white',lw=.45)
 ax.text(-8.3,i,label,ha='right',va='center')
ax.set(yticks=[],xticks=[-5,0,5,10,15],xlim=(-8,18),ylim=(5.5,-.5),xlabel='Прогноз минус RF, п.п.')
ax.axvspan(-5,5,color='#e6f4f3',zorder=-2);ax.axvline(0,color=teal);ax.grid(axis='x');ax.spines['left'].set_visible(False)
end('03_errors')
f,axes=fig(2,3.26,8,width_ratios=[1,1.2])
for ax,B,labels,title in [(axes[0],u,['2/7','2/8','2/11','3/6','3/8','4/10','5/11','6/9','7/11','6 R','4 S','2 S'],'Центральные поля'),(axes[1],w,list(map(str,w.field)),'Нецентральные поля')]:
 y=np.arange(len(B))
 ax.hlines(y,B.RF,B.pred,color='#91a5b4',lw=1.8)
 ax.scatter(B.RF,y,label='RF',s=30,c=navy);ax.scatter(B.pred,y,label='Прогноз',marker='D',s=27,ec=red,fc='none',lw=1.35)
 ax.set(yticks=y,yticklabels=labels,title=title,xlabel='Удержание, %')
 ax.tick_params(axis='y',labelsize=8.6)
 ax.invert_yaxis();ax.grid(axis='x')
axes[0].legend(loc='upper left',ncol=1,handletextpad=.2)
end('04_fields')
f,axes=fig(2,2.85,8,width_ratios=[1,1])
ab=pd.read_csv(out/'ablation.csv')
keys=['chi','PS','D','full']
for ax,metric,title in zip(axes,['error','agreement'],['Ошибка доли, п.п.','Совпадение меток, %']):
 for d,col,off,label in [('same_field_holdout',blue,-.17,'80 режимов'),('new_fields_5000',red,.17,'12 режимов')]:
  X=ab[ab.group==d].assign(error=ab.error.abs()).groupby('variant')[metric].mean().loc[keys]
  ax.barh(np.arange(4)+off,X,color=col,height=.29,label=label)
  for j,v in enumerate(X):ax.text(v+(.25 if metric=='error' else .36),j+off,('%0.2f'%v).replace('.',','),va='center',fontsize=8.5)
 ax.set(yticks=np.arange(4),yticklabels=['Без поправок','Только старт','Только D','Обе поправки'] if metric=='error' else [],title=title,xlim=(0,17.4) if metric=='error' else (80,100))
 ax.invert_yaxis();ax.grid(axis='x')
axes[0].legend(loc='lower right',fontsize=8)
end('05_components')
f,axes=fig(2,3.1,8,width_ratios=[1,1.6])
ax=axes[0]
ax.add_patch(Circle((0,0),8,ec=gray,fc='#f2f7fa',ls='--'))
for i in range(12):
 q=2*np.pi*i/12
 x,y=10*np.cos(q),10*np.sin(q)
 ax.add_patch(Circle((x,y),1.5,fc=[blue,red,teal][i%3]))
 ax.text(x,y,'ABC'[i%3],ha='center',va='center',color='white',weight='bold',fontsize=9)
ax.plot([0,8],[0,0],color=navy);ax.text(2.9,.65,'8 мм',ha='center')
ax.set(xlim=(-12,12),ylim=(-12,12),aspect='equal',title='Поперечное сечение');ax.axis('off')
ax=axes[1]
B=pd.concat([h[h.field.between(100,105)],s[s.field.between(102,103)]])
y=np.arange(8);ax.barh(y-.17,B.RF,height=.29,label='RF',color=navy);ax.barh(y+.17,B.pred,height=.29,label='Прогноз',color=teal)
ax.set(yticks=y,yticklabels=['0,65   R','0,65   S','1   R','1   S','2   R','2   S','1   R','1   S'],xlabel='Удержание, %',title='Первые 6 режимов — 1 000 RF, два нижних — 5 000 RF',xlim=(0,102))
ax.title.set_fontsize(9);ax.axhline(5.5,color=gray,lw=.7)
ax.invert_yaxis();ax.grid(axis='x');ax.legend(loc='lower right',ncol=2,handlelength=1)
end('06_device')

