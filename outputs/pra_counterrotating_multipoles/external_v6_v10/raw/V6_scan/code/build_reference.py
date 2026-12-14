"""Generate independent explicit fixed-step DOP853 stepping from SciPy's published tableau."""
from pathlib import Path
from scipy.integrate._ivp import dop853_coefficients as d
root=Path(__file__).resolve().parent
s=(root/'scan.cpp').read_text()
s=s.replace('double si[3],co[3]','double si[12],co[12]')
start=s.index('x=fm(d1,u,x);y=fm(d1,w,y);kick<p,n>')
end=s.index('\n V bx=',start)
lines=['V Kx[12],Ky[12],Ku[12],Kw[12];']
for i in range(12):
    lines+=['{V sx=ox,sy=oy,su=ou,sw=ow;']
    for j in range(i):
        a=d.A[i,j]
        if a:
            lines += [f'sx=fm(v(h*({a:.17g})),Kx[{j}],sx);sy=fm(v(h*({a:.17g})),Ky[{j}],sy);su=fm(v(h*({a:.17g})),Ku[{j}],su);sw=fm(v(h*({a:.17g})),Kw[{j}],sw);']
    lines += [f'Kx[{i}]=su;Ky[{i}]=sw;Ku[{i}]=v(0);Kw[{i}]=v(0);kick<p,n>(sx,sy,Ku[{i}],Kw[{i}],ph.si[{i}],ph.co[{i}],1,g,beta);}}']
lines+=['x=ox;y=oy;u=ou;w=ow;']
for i,b in enumerate(d.B):
    if b: lines += [f'x=fm(v(h*({b:.17g})),Kx[{i}],x);y=fm(v(h*({b:.17g})),Ky[{i}],y);u=fm(v(h*({b:.17g})),Ku[{i}],u);w=fm(v(h*({b:.17g})),Kw[{i}],w);']
s=s[:start]+'\n'.join(lines)+s[end:]
s=s.replace('double c[3]={w1/2,.5,1-w1/2};for(int l=0;l<3;l++)','double c[12]={'+','.join(f'{x:.17g}' for x in d.C[:12])+'};for(int l=0;l<12;l++)')
(root/'reference.cpp').write_text(s)
