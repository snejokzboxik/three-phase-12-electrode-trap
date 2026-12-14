#ifdef PORTABLE
#include "portable.hpp"
#else
#include <immintrin.h>
#endif
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
#include <fstream>
#include <omp.h>
using V=__m512d; inline V v(double a){return _mm512_set1_pd(a);} inline V add(V a,V b){return _mm512_add_pd(a,b);} inline V sub(V a,V b){return _mm512_sub_pd(a,b);} inline V mul(V a,V b){return _mm512_mul_pd(a,b);} inline V fm(V a,V b,V c){return _mm512_fmadd_pd(a,b,c);} 
struct C{V x,y;}; inline C cm(C a,C b){return {sub(mul(a.x,b.x),mul(a.y,b.y)),add(mul(a.x,b.y),mul(a.y,b.x))};} template<int k> inline C powz(C z){if constexpr(k==1)return z;else if constexpr(k%2==0){auto a=powz<k/2>(z);return cm(a,a);}else return cm(powz<k-1>(z),z);}
struct Init{double x,y,u,w;}; struct Result{double time;int status;}; struct Job{int p,n,s,b;}; struct Phase{double si[12],co[12];};
constexpr double w1=1.3512071919596578,w0=-1.7024143839193153; const double pi=acos(-1.0); double gref=4*.541339569943*.009546882869;
std::vector<Init> starts; std::vector<Phase> phases; int steps,Nperiod=1000; double h;
inline double norm2(double x,double y){return x*x+y*y;}
// Hermite continuous extension: test Bezier control hull, subdivide to bracket first outside. Not exact dense RF solution.
bool outside(double x0,double y0,double x1,double y1,double x2,double y2,double x3,double y3,double l,double r,int depth,double &out){if(norm2(x0,y0)>=1){out=l;return true;}if(norm2(x1,y1)<1&&norm2(x2,y2)<1&&norm2(x3,y3)<1)return false;if(depth==0){if(norm2(x3,y3)>=1){out=r;return true;}return false;}double a=(x0+x1)/2,b=(y0+y1)/2,c=(x1+x2)/2,d=(y1+y2)/2,e=(x2+x3)/2,f=(y2+y3)/2,g=(a+c)/2,i=(b+d)/2,j=(c+e)/2,k=(d+f)/2,m=(g+j)/2,n=(i+k)/2,mid=(l+r)/2;return outside(x0,y0,a,b,g,i,m,n,l,mid,depth-1,out)||outside(m,n,j,k,e,f,x3,y3,mid,r,depth-1,out);}
template<int p,int n> inline void kick(V x,V y,V &u,V &w,double si,double co,double dt,double g,double beta){C z{x,y};auto a=powz<p-1>(z); auto b=powz<n-1>(z);V s=v(si),c=v(co),B=v(beta);V re=add(a.x,mul(B,b.x)),im=add(a.y,mul(B,b.y)),dr=sub(a.x,mul(B,b.x)),di=sub(a.y,mul(B,b.y));V ax=sub(mul(c,di),mul(s,re)),ay=add(mul(s,im),mul(c,dr));u=fm(v(dt*g),ax,u);w=fm(v(dt*g),ay,w);}
template<int p,int n> void run(Job j,Result* results){double g_launch=gref*(j.s==0?.5:j.s==1?1:2),beta=j.b*.1; double g=std::getenv("FIXED_WALL")?g_launch/std::sqrt(1+beta*beta):g_launch;
for(size_t k=0;k<starts.size();k+=8){alignas(64) double X[8],Y[8],U[8],W[8];unsigned live=255;for(int a=0;a<8;a++){auto t=starts[k+a]; double x=t.x,y=t.y,ux=t.u*g_launch,uy=t.w*g_launch;double pr=1,pii=0,nr=1,ni=0,dr=1,di=0,er=1,ei=0;for(int l=1;l<n;l++){double tmp=nr*x-ni*y;ni=nr*y+ni*x;nr=tmp;if(l==p-1){pr=nr;pii=ni;}if(l==p-2){dr=nr;di=ni;}if(l==n-2){er=nr;ei=ni;}}
 double ax=g*(pii-beta*ni),ay=g*(pr-beta*nr);double dx=-g*((p-1)*di-beta*(n-1)*ei),dy=-g*((p-1)*dr-beta*(n-1)*er);
 X[a]=x-ax;Y[a]=y-ay;U[a]=ux+dx*ux+dy*uy+g*(pr+beta*nr);W[a]=uy+dy*ux-dx*uy-g*(pii+beta*ni);
 results[k+a]={double(Nperiod),1};if(norm2(X[a],Y[a])>=1){live&=~(1u<<a);results[k+a]={0,2};X[a]=Y[a]=U[a]=W[a]=0;}}
 V x=_mm512_load_pd(X),y=_mm512_load_pd(Y),u=_mm512_load_pd(U),w=_mm512_load_pd(W);V d1=v(h*w1/2),d2=v(h*(w1+w0)/2);
 for(int it=0;it<Nperiod*steps && live;it++){V ox=x,oy=y,ou=u,ow=w;auto &ph=phases[it%steps];V Kx[12],Ky[12],Ku[12],Kw[12];
{V sx=ox,sy=oy,su=ou,sw=ow;
Kx[0]=su;Ky[0]=sw;Ku[0]=v(0);Kw[0]=v(0);kick<p,n>(sx,sy,Ku[0],Kw[0],ph.si[0],ph.co[0],1,g,beta);}
{V sx=ox,sy=oy,su=ou,sw=ow;
sx=fm(v(h*(0.05260015195876773)),Kx[0],sx);sy=fm(v(h*(0.05260015195876773)),Ky[0],sy);su=fm(v(h*(0.05260015195876773)),Ku[0],su);sw=fm(v(h*(0.05260015195876773)),Kw[0],sw);
Kx[1]=su;Ky[1]=sw;Ku[1]=v(0);Kw[1]=v(0);kick<p,n>(sx,sy,Ku[1],Kw[1],ph.si[1],ph.co[1],1,g,beta);}
{V sx=ox,sy=oy,su=ou,sw=ow;
sx=fm(v(h*(0.0197250569845379)),Kx[0],sx);sy=fm(v(h*(0.0197250569845379)),Ky[0],sy);su=fm(v(h*(0.0197250569845379)),Ku[0],su);sw=fm(v(h*(0.0197250569845379)),Kw[0],sw);
sx=fm(v(h*(0.059175170953613701)),Kx[1],sx);sy=fm(v(h*(0.059175170953613701)),Ky[1],sy);su=fm(v(h*(0.059175170953613701)),Ku[1],su);sw=fm(v(h*(0.059175170953613701)),Kw[1],sw);
Kx[2]=su;Ky[2]=sw;Ku[2]=v(0);Kw[2]=v(0);kick<p,n>(sx,sy,Ku[2],Kw[2],ph.si[2],ph.co[2],1,g,beta);}
{V sx=ox,sy=oy,su=ou,sw=ow;
sx=fm(v(h*(0.029587585476806851)),Kx[0],sx);sy=fm(v(h*(0.029587585476806851)),Ky[0],sy);su=fm(v(h*(0.029587585476806851)),Ku[0],su);sw=fm(v(h*(0.029587585476806851)),Kw[0],sw);
sx=fm(v(h*(0.088762756430420545)),Kx[2],sx);sy=fm(v(h*(0.088762756430420545)),Ky[2],sy);su=fm(v(h*(0.088762756430420545)),Ku[2],su);sw=fm(v(h*(0.088762756430420545)),Kw[2],sw);
Kx[3]=su;Ky[3]=sw;Ku[3]=v(0);Kw[3]=v(0);kick<p,n>(sx,sy,Ku[3],Kw[3],ph.si[3],ph.co[3],1,g,beta);}
{V sx=ox,sy=oy,su=ou,sw=ow;
sx=fm(v(h*(0.24136513415926669)),Kx[0],sx);sy=fm(v(h*(0.24136513415926669)),Ky[0],sy);su=fm(v(h*(0.24136513415926669)),Ku[0],su);sw=fm(v(h*(0.24136513415926669)),Kw[0],sw);
sx=fm(v(h*(-0.88454947932828609)),Kx[2],sx);sy=fm(v(h*(-0.88454947932828609)),Ky[2],sy);su=fm(v(h*(-0.88454947932828609)),Ku[2],su);sw=fm(v(h*(-0.88454947932828609)),Kw[2],sw);
sx=fm(v(h*(0.92483400326179199)),Kx[3],sx);sy=fm(v(h*(0.92483400326179199)),Ky[3],sy);su=fm(v(h*(0.92483400326179199)),Ku[3],su);sw=fm(v(h*(0.92483400326179199)),Kw[3],sw);
Kx[4]=su;Ky[4]=sw;Ku[4]=v(0);Kw[4]=v(0);kick<p,n>(sx,sy,Ku[4],Kw[4],ph.si[4],ph.co[4],1,g,beta);}
{V sx=ox,sy=oy,su=ou,sw=ow;
sx=fm(v(h*(0.037037037037037035)),Kx[0],sx);sy=fm(v(h*(0.037037037037037035)),Ky[0],sy);su=fm(v(h*(0.037037037037037035)),Ku[0],su);sw=fm(v(h*(0.037037037037037035)),Kw[0],sw);
sx=fm(v(h*(0.17082860872947386)),Kx[3],sx);sy=fm(v(h*(0.17082860872947386)),Ky[3],sy);su=fm(v(h*(0.17082860872947386)),Ku[3],su);sw=fm(v(h*(0.17082860872947386)),Kw[3],sw);
sx=fm(v(h*(0.12546768756682242)),Kx[4],sx);sy=fm(v(h*(0.12546768756682242)),Ky[4],sy);su=fm(v(h*(0.12546768756682242)),Ku[4],su);sw=fm(v(h*(0.12546768756682242)),Kw[4],sw);
Kx[5]=su;Ky[5]=sw;Ku[5]=v(0);Kw[5]=v(0);kick<p,n>(sx,sy,Ku[5],Kw[5],ph.si[5],ph.co[5],1,g,beta);}
{V sx=ox,sy=oy,su=ou,sw=ow;
sx=fm(v(h*(0.037109375)),Kx[0],sx);sy=fm(v(h*(0.037109375)),Ky[0],sy);su=fm(v(h*(0.037109375)),Ku[0],su);sw=fm(v(h*(0.037109375)),Kw[0],sw);
sx=fm(v(h*(0.17025221101954405)),Kx[3],sx);sy=fm(v(h*(0.17025221101954405)),Ky[3],sy);su=fm(v(h*(0.17025221101954405)),Ku[3],su);sw=fm(v(h*(0.17025221101954405)),Kw[3],sw);
sx=fm(v(h*(0.060216538980455959)),Kx[4],sx);sy=fm(v(h*(0.060216538980455959)),Ky[4],sy);su=fm(v(h*(0.060216538980455959)),Ku[4],su);sw=fm(v(h*(0.060216538980455959)),Kw[4],sw);
sx=fm(v(h*(-0.017578125)),Kx[5],sx);sy=fm(v(h*(-0.017578125)),Ky[5],sy);su=fm(v(h*(-0.017578125)),Ku[5],su);sw=fm(v(h*(-0.017578125)),Kw[5],sw);
Kx[6]=su;Ky[6]=sw;Ku[6]=v(0);Kw[6]=v(0);kick<p,n>(sx,sy,Ku[6],Kw[6],ph.si[6],ph.co[6],1,g,beta);}
{V sx=ox,sy=oy,su=ou,sw=ow;
sx=fm(v(h*(0.037092000118504789)),Kx[0],sx);sy=fm(v(h*(0.037092000118504789)),Ky[0],sy);su=fm(v(h*(0.037092000118504789)),Ku[0],su);sw=fm(v(h*(0.037092000118504789)),Kw[0],sw);
sx=fm(v(h*(0.17038392571223998)),Kx[3],sx);sy=fm(v(h*(0.17038392571223998)),Ky[3],sy);su=fm(v(h*(0.17038392571223998)),Ku[3],su);sw=fm(v(h*(0.17038392571223998)),Kw[3],sw);
sx=fm(v(h*(0.10726203044637328)),Kx[4],sx);sy=fm(v(h*(0.10726203044637328)),Ky[4],sy);su=fm(v(h*(0.10726203044637328)),Ku[4],su);sw=fm(v(h*(0.10726203044637328)),Kw[4],sw);
sx=fm(v(h*(-0.015319437748624402)),Kx[5],sx);sy=fm(v(h*(-0.015319437748624402)),Ky[5],sy);su=fm(v(h*(-0.015319437748624402)),Ku[5],su);sw=fm(v(h*(-0.015319437748624402)),Kw[5],sw);
sx=fm(v(h*(0.0082737891638140233)),Kx[6],sx);sy=fm(v(h*(0.0082737891638140233)),Ky[6],sy);su=fm(v(h*(0.0082737891638140233)),Ku[6],su);sw=fm(v(h*(0.0082737891638140233)),Kw[6],sw);
Kx[7]=su;Ky[7]=sw;Ku[7]=v(0);Kw[7]=v(0);kick<p,n>(sx,sy,Ku[7],Kw[7],ph.si[7],ph.co[7],1,g,beta);}
{V sx=ox,sy=oy,su=ou,sw=ow;
sx=fm(v(h*(0.62411095871607569)),Kx[0],sx);sy=fm(v(h*(0.62411095871607569)),Ky[0],sy);su=fm(v(h*(0.62411095871607569)),Ku[0],su);sw=fm(v(h*(0.62411095871607569)),Kw[0],sw);
sx=fm(v(h*(-3.3608926294469414)),Kx[3],sx);sy=fm(v(h*(-3.3608926294469414)),Ky[3],sy);su=fm(v(h*(-3.3608926294469414)),Ku[3],su);sw=fm(v(h*(-3.3608926294469414)),Kw[3],sw);
sx=fm(v(h*(-0.86821934684172597)),Kx[4],sx);sy=fm(v(h*(-0.86821934684172597)),Ky[4],sy);su=fm(v(h*(-0.86821934684172597)),Ku[4],su);sw=fm(v(h*(-0.86821934684172597)),Kw[4],sw);
sx=fm(v(h*(27.59209969944671)),Kx[5],sx);sy=fm(v(h*(27.59209969944671)),Ky[5],sy);su=fm(v(h*(27.59209969944671)),Ku[5],su);sw=fm(v(h*(27.59209969944671)),Kw[5],sw);
sx=fm(v(h*(20.154067550477894)),Kx[6],sx);sy=fm(v(h*(20.154067550477894)),Ky[6],sy);su=fm(v(h*(20.154067550477894)),Ku[6],su);sw=fm(v(h*(20.154067550477894)),Kw[6],sw);
sx=fm(v(h*(-43.489884181069961)),Kx[7],sx);sy=fm(v(h*(-43.489884181069961)),Ky[7],sy);su=fm(v(h*(-43.489884181069961)),Ku[7],su);sw=fm(v(h*(-43.489884181069961)),Kw[7],sw);
Kx[8]=su;Ky[8]=sw;Ku[8]=v(0);Kw[8]=v(0);kick<p,n>(sx,sy,Ku[8],Kw[8],ph.si[8],ph.co[8],1,g,beta);}
{V sx=ox,sy=oy,su=ou,sw=ow;
sx=fm(v(h*(0.47766253643826434)),Kx[0],sx);sy=fm(v(h*(0.47766253643826434)),Ky[0],sy);su=fm(v(h*(0.47766253643826434)),Ku[0],su);sw=fm(v(h*(0.47766253643826434)),Kw[0],sw);
sx=fm(v(h*(-2.4881146199716677)),Kx[3],sx);sy=fm(v(h*(-2.4881146199716677)),Ky[3],sy);su=fm(v(h*(-2.4881146199716677)),Ku[3],su);sw=fm(v(h*(-2.4881146199716677)),Kw[3],sw);
sx=fm(v(h*(-0.59029082683684297)),Kx[4],sx);sy=fm(v(h*(-0.59029082683684297)),Ky[4],sy);su=fm(v(h*(-0.59029082683684297)),Ku[4],su);sw=fm(v(h*(-0.59029082683684297)),Kw[4],sw);
sx=fm(v(h*(21.230051448181193)),Kx[5],sx);sy=fm(v(h*(21.230051448181193)),Ky[5],sy);su=fm(v(h*(21.230051448181193)),Ku[5],su);sw=fm(v(h*(21.230051448181193)),Kw[5],sw);
sx=fm(v(h*(15.279233632882423)),Kx[6],sx);sy=fm(v(h*(15.279233632882423)),Ky[6],sy);su=fm(v(h*(15.279233632882423)),Ku[6],su);sw=fm(v(h*(15.279233632882423)),Kw[6],sw);
sx=fm(v(h*(-33.288210968984863)),Kx[7],sx);sy=fm(v(h*(-33.288210968984863)),Ky[7],sy);su=fm(v(h*(-33.288210968984863)),Ku[7],su);sw=fm(v(h*(-33.288210968984863)),Kw[7],sw);
sx=fm(v(h*(-0.020331201708508627)),Kx[8],sx);sy=fm(v(h*(-0.020331201708508627)),Ky[8],sy);su=fm(v(h*(-0.020331201708508627)),Ku[8],su);sw=fm(v(h*(-0.020331201708508627)),Kw[8],sw);
Kx[9]=su;Ky[9]=sw;Ku[9]=v(0);Kw[9]=v(0);kick<p,n>(sx,sy,Ku[9],Kw[9],ph.si[9],ph.co[9],1,g,beta);}
{V sx=ox,sy=oy,su=ou,sw=ow;
sx=fm(v(h*(-0.9371424300859873)),Kx[0],sx);sy=fm(v(h*(-0.9371424300859873)),Ky[0],sy);su=fm(v(h*(-0.9371424300859873)),Ku[0],su);sw=fm(v(h*(-0.9371424300859873)),Kw[0],sw);
sx=fm(v(h*(5.1863724288440638)),Kx[3],sx);sy=fm(v(h*(5.1863724288440638)),Ky[3],sy);su=fm(v(h*(5.1863724288440638)),Ku[3],su);sw=fm(v(h*(5.1863724288440638)),Kw[3],sw);
sx=fm(v(h*(1.0914373489967295)),Kx[4],sx);sy=fm(v(h*(1.0914373489967295)),Ky[4],sy);su=fm(v(h*(1.0914373489967295)),Ku[4],su);sw=fm(v(h*(1.0914373489967295)),Kw[4],sw);
sx=fm(v(h*(-8.1497870107469268)),Kx[5],sx);sy=fm(v(h*(-8.1497870107469268)),Ky[5],sy);su=fm(v(h*(-8.1497870107469268)),Ku[5],su);sw=fm(v(h*(-8.1497870107469268)),Kw[5],sw);
sx=fm(v(h*(-18.520065659996959)),Kx[6],sx);sy=fm(v(h*(-18.520065659996959)),Ky[6],sy);su=fm(v(h*(-18.520065659996959)),Ku[6],su);sw=fm(v(h*(-18.520065659996959)),Kw[6],sw);
sx=fm(v(h*(22.739487099350505)),Kx[7],sx);sy=fm(v(h*(22.739487099350505)),Ky[7],sy);su=fm(v(h*(22.739487099350505)),Ku[7],su);sw=fm(v(h*(22.739487099350505)),Kw[7],sw);
sx=fm(v(h*(2.4936055526796523)),Kx[8],sx);sy=fm(v(h*(2.4936055526796523)),Ky[8],sy);su=fm(v(h*(2.4936055526796523)),Ku[8],su);sw=fm(v(h*(2.4936055526796523)),Kw[8],sw);
sx=fm(v(h*(-3.0467644718982196)),Kx[9],sx);sy=fm(v(h*(-3.0467644718982196)),Ky[9],sy);su=fm(v(h*(-3.0467644718982196)),Ku[9],su);sw=fm(v(h*(-3.0467644718982196)),Kw[9],sw);
Kx[10]=su;Ky[10]=sw;Ku[10]=v(0);Kw[10]=v(0);kick<p,n>(sx,sy,Ku[10],Kw[10],ph.si[10],ph.co[10],1,g,beta);}
{V sx=ox,sy=oy,su=ou,sw=ow;
sx=fm(v(h*(2.273310147516538)),Kx[0],sx);sy=fm(v(h*(2.273310147516538)),Ky[0],sy);su=fm(v(h*(2.273310147516538)),Ku[0],su);sw=fm(v(h*(2.273310147516538)),Kw[0],sw);
sx=fm(v(h*(-10.534495466737249)),Kx[3],sx);sy=fm(v(h*(-10.534495466737249)),Ky[3],sy);su=fm(v(h*(-10.534495466737249)),Ku[3],su);sw=fm(v(h*(-10.534495466737249)),Kw[3],sw);
sx=fm(v(h*(-2.0008720582248625)),Kx[4],sx);sy=fm(v(h*(-2.0008720582248625)),Ky[4],sy);su=fm(v(h*(-2.0008720582248625)),Ku[4],su);sw=fm(v(h*(-2.0008720582248625)),Kw[4],sw);
sx=fm(v(h*(-17.958931863118799)),Kx[5],sx);sy=fm(v(h*(-17.958931863118799)),Ky[5],sy);su=fm(v(h*(-17.958931863118799)),Ku[5],su);sw=fm(v(h*(-17.958931863118799)),Kw[5],sw);
sx=fm(v(h*(27.94888452941996)),Kx[6],sx);sy=fm(v(h*(27.94888452941996)),Ky[6],sy);su=fm(v(h*(27.94888452941996)),Ku[6],su);sw=fm(v(h*(27.94888452941996)),Kw[6],sw);
sx=fm(v(h*(-2.8589982771350235)),Kx[7],sx);sy=fm(v(h*(-2.8589982771350235)),Ky[7],sy);su=fm(v(h*(-2.8589982771350235)),Ku[7],su);sw=fm(v(h*(-2.8589982771350235)),Kw[7],sw);
sx=fm(v(h*(-8.8728569335306293)),Kx[8],sx);sy=fm(v(h*(-8.8728569335306293)),Ky[8],sy);su=fm(v(h*(-8.8728569335306293)),Ku[8],su);sw=fm(v(h*(-8.8728569335306293)),Kw[8],sw);
sx=fm(v(h*(12.360567175794303)),Kx[9],sx);sy=fm(v(h*(12.360567175794303)),Ky[9],sy);su=fm(v(h*(12.360567175794303)),Ku[9],su);sw=fm(v(h*(12.360567175794303)),Kw[9],sw);
sx=fm(v(h*(0.64339274601576357)),Kx[10],sx);sy=fm(v(h*(0.64339274601576357)),Ky[10],sy);su=fm(v(h*(0.64339274601576357)),Ku[10],su);sw=fm(v(h*(0.64339274601576357)),Kw[10],sw);
Kx[11]=su;Ky[11]=sw;Ku[11]=v(0);Kw[11]=v(0);kick<p,n>(sx,sy,Ku[11],Kw[11],ph.si[11],ph.co[11],1,g,beta);}
x=ox;y=oy;u=ou;w=ow;
x=fm(v(h*(0.054293734116568765)),Kx[0],x);y=fm(v(h*(0.054293734116568765)),Ky[0],y);u=fm(v(h*(0.054293734116568765)),Ku[0],u);w=fm(v(h*(0.054293734116568765)),Kw[0],w);
x=fm(v(h*(4.4503128927524092)),Kx[5],x);y=fm(v(h*(4.4503128927524092)),Ky[5],y);u=fm(v(h*(4.4503128927524092)),Ku[5],u);w=fm(v(h*(4.4503128927524092)),Kw[5],w);
x=fm(v(h*(1.8915178993145003)),Kx[6],x);y=fm(v(h*(1.8915178993145003)),Ky[6],y);u=fm(v(h*(1.8915178993145003)),Ku[6],u);w=fm(v(h*(1.8915178993145003)),Kw[6],w);
x=fm(v(h*(-5.8012039600105849)),Kx[7],x);y=fm(v(h*(-5.8012039600105849)),Ky[7],y);u=fm(v(h*(-5.8012039600105849)),Ku[7],u);w=fm(v(h*(-5.8012039600105849)),Kw[7],w);
x=fm(v(h*(0.3111643669578199)),Kx[8],x);y=fm(v(h*(0.3111643669578199)),Ky[8],y);u=fm(v(h*(0.3111643669578199)),Ku[8],u);w=fm(v(h*(0.3111643669578199)),Kw[8],w);
x=fm(v(h*(-0.15216094966251609)),Kx[9],x);y=fm(v(h*(-0.15216094966251609)),Ky[9],y);u=fm(v(h*(-0.15216094966251609)),Ku[9],u);w=fm(v(h*(-0.15216094966251609)),Kw[9],w);
x=fm(v(h*(0.20136540080403034)),Kx[10],x);y=fm(v(h*(0.20136540080403034)),Ky[10],y);u=fm(v(h*(0.20136540080403034)),Ku[10],u);w=fm(v(h*(0.20136540080403034)),Kw[10],w);
x=fm(v(h*(0.044710615727772587)),Kx[11],x);y=fm(v(h*(0.044710615727772587)),Ky[11],y);u=fm(v(h*(0.044710615727772587)),Ku[11],u);w=fm(v(h*(0.044710615727772587)),Kw[11],w);
 V bx=fm(v(h/3),ou,ox),by=fm(v(h/3),ow,oy),cx=fm(v(-h/3),u,x),cy=fm(v(-h/3),w,y);V r1=fm(bx,bx,mul(by,by)),r2=fm(cx,cx,mul(cy,cy)),r3=fm(x,x,mul(y,y));unsigned cand=live&(_mm512_cmp_pd_mask(r1,v(1),_CMP_NLT_UQ)|_mm512_cmp_pd_mask(r2,v(1),_CMP_NLT_UQ)|_mm512_cmp_pd_mask(r3,v(1),_CMP_NLT_UQ));if(cand){alignas(64) double xx[8],yy[8],bb[8],dd[8],cc[8],ee[8],oo[8],pp[8];_mm512_store_pd(xx,x);_mm512_store_pd(yy,y);_mm512_store_pd(bb,bx);_mm512_store_pd(dd,by);_mm512_store_pd(cc,cx);_mm512_store_pd(ee,cy);_mm512_store_pd(oo,ox);_mm512_store_pd(pp,oy);for(int a=0;a<8;a++)if(cand&(1<<a)){double t;if(!std::isfinite(xx[a])||!std::isfinite(yy[a])||!std::isfinite(cc[a])||!std::isfinite(ee[a])){results[k+a]={double(it)/steps,3};live&=~(1u<<a);}else if(outside(oo[a],pp[a],bb[a],dd[a],cc[a],ee[a],xx[a],yy[a],0,1,18,t)){results[k+a]={(it+t)/steps,0};live&=~(1u<<a);}}x=_mm512_maskz_mov_pd(live,x);y=_mm512_maskz_mov_pd(live,y);u=_mm512_maskz_mov_pd(live,u);w=_mm512_maskz_mov_pd(live,w);}
 }
}}
void dispatch(Job j,Result*r){if(j.p==2&&j.n==6)run<2,6>(j,r);else if(j.p==3&&j.n==7)run<3,7>(j,r);else if(j.p==5&&j.n==9)run<5,9>(j,r);else if(j.p==3&&j.n==4)run<3,4>(j,r);else if(j.p==4&&j.n==8)run<4,8>(j,r);else if(j.p==4&&j.n==12)run<4,12>(j,r);else if(j.p==3&&j.n==8)run<3,8>(j,r);else if(j.p==4&&j.n==10)run<4,10>(j,r);else if(j.p==6&&j.n==11)run<6,11>(j,r);else abort();}
int main(int argc,char**argv){if(argc<5)return 1;steps=atoi(argv[1]);h=2*pi/steps;std::ifstream st(argv[2]);Init a;while(st>>a.x>>a.y>>a.u>>a.w)starts.push_back(a);if(starts.size()%8||starts.empty())return 2;std::ifstream jf(argv[3]);std::vector<Job> jobs;Job j;while(jf>>j.p>>j.n>>j.s>>j.b)jobs.push_back(j);for(int i=0;i<steps;i++){Phase q;double t=i*h;double c[12]={0,0.05260015195876773,0.078900227938151601,0.1183503419072274,0.28164965809277259,0.33333333333333331,0.25,0.30769230769230771,0.6512820512820513,0.59999999999999998,0.8571428571428571,1};for(int l=0;l<12;l++){q.si[l]=sin(t+c[l]*h);q.co[l]=cos(t+c[l]*h);}phases.push_back(q);}std::string prefix=argv[4];
#pragma omp parallel for schedule(dynamic,1) num_threads(4)
for(size_t i=0;i<jobs.size();i++){auto j=jobs[i];std::vector<Result> r(starts.size());dispatch(j,r.data());char name[256];snprintf(name,sizeof(name),"%s/%d_%d_%d_%d.csv",prefix.c_str(),j.p,j.n,j.s,j.b);FILE*f=fopen(name,"w");if(!f)abort();fprintf(f,"id,status,exit_rf\n");int kept=0,err=0;for(size_t k=0;k<r.size();k++){fprintf(f,"%zu,%d,%.10f\n",k,r[k].status,r[k].time);kept+=(r[k].status==1);err+=(r[k].status==3);}fclose(f);
#pragma omp critical
{printf("%zu/%zu %d %d %d %d %d %d\n",i+1,jobs.size(),j.p,j.n,j.s,j.b,kept,err);fflush(stdout);}}
}
