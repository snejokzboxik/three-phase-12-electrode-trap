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
struct Init{double x,y,u,w;}; struct Result{double time;int status;}; struct Job{int p,n,s,b;}; struct Phase{double si[3],co[3];};
constexpr double w1=1.3512071919596578,w0=-1.7024143839193153; const double pi=acos(-1.0); double gref=4*.541339569943*.009546882869;
std::vector<Init> starts; std::vector<Phase> phases; int steps,Nperiod=1000; double h; thread_local double threshold2=1.;
inline double norm2(double x,double y){return x*x+y*y;}
// Hermite continuous extension: test Bezier control hull, subdivide to bracket first outside. Not exact dense RF solution.
bool outside(double x0,double y0,double x1,double y1,double x2,double y2,double x3,double y3,double l,double r,int depth,double &out){if(norm2(x0,y0)>=threshold2){out=l;return true;}if(norm2(x1,y1)<threshold2&&norm2(x2,y2)<threshold2&&norm2(x3,y3)<threshold2)return false;if(depth==0){if(norm2(x3,y3)>=threshold2){out=r;return true;}return false;}double a=(x0+x1)/2,b=(y0+y1)/2,c=(x1+x2)/2,d=(y1+y2)/2,e=(x2+x3)/2,f=(y2+y3)/2,g=(a+c)/2,i=(b+d)/2,j=(c+e)/2,k=(d+f)/2,m=(g+j)/2,n=(i+k)/2,mid=(l+r)/2;return outside(x0,y0,a,b,g,i,m,n,l,mid,depth-1,out)||outside(m,n,j,k,e,f,x3,y3,mid,r,depth-1,out);}
template<int p,int n> inline void kick(V x,V y,V &u,V &w,double si,double co,double dt,double g,double beta){C z{x,y};auto a=powz<p-1>(z); auto b=powz<n-1>(z);V s=v(si),c=v(co),B=v(beta);V re=add(a.x,mul(B,b.x)),im=add(a.y,mul(B,b.y)),dr=sub(a.x,mul(B,b.x)),di=sub(a.y,mul(B,b.y));V ax=sub(mul(c,di),mul(s,re)),ay=add(mul(s,im),mul(c,dr));u=fm(v(dt*g),ax,u);w=fm(v(dt*g),ay,w);}
template<int p,int n> void run(Job j,Result* results){double g_launch=gref*(j.s==0?.5:j.s==1?1:2),beta=j.b*.1; double g=g_launch; double bmax=(p==3&&n==4)?1.3:(p==4&&n==8)?1.2:1.0; double a=std::getenv("EXTENDED")?1+g*(1+bmax):1.; threshold2=a*a;
for(size_t k=0;k<starts.size();k+=8){alignas(64) double X[8],Y[8],U[8],W[8];unsigned live=255;for(int a=0;a<8;a++){auto t=starts[k+a]; double x=t.x,y=t.y,ux=t.u*g_launch,uy=t.w*g_launch;double pr=1,pii=0,nr=1,ni=0,dr=1,di=0,er=1,ei=0;for(int l=1;l<n;l++){double tmp=nr*x-ni*y;ni=nr*y+ni*x;nr=tmp;if(l==p-1){pr=nr;pii=ni;}if(l==p-2){dr=nr;di=ni;}if(l==n-2){er=nr;ei=ni;}}
 double ax=g*(pii-beta*ni),ay=g*(pr-beta*nr);double dx=-g*((p-1)*di-beta*(n-1)*ei),dy=-g*((p-1)*dr-beta*(n-1)*er);
 X[a]=x-ax;Y[a]=y-ay;U[a]=ux+dx*ux+dy*uy+g*(pr+beta*nr);W[a]=uy+dy*ux-dx*uy-g*(pii+beta*ni);
 results[k+a]={double(Nperiod),1};if(norm2(X[a],Y[a])>=threshold2){live&=~(1u<<a);results[k+a]={0,2};X[a]=Y[a]=U[a]=W[a]=0;}}
 V x=_mm512_load_pd(X),y=_mm512_load_pd(Y),u=_mm512_load_pd(U),w=_mm512_load_pd(W);V d1=v(h*w1/2),d2=v(h*(w1+w0)/2);
 for(int it=0;it<Nperiod*steps && live;it++){V ox=x,oy=y,ou=u,ow=w;auto &ph=phases[it%steps];x=fm(d1,u,x);y=fm(d1,w,y);kick<p,n>(x,y,u,w,ph.si[0],ph.co[0],h*w1,g,beta);x=fm(d2,u,x);y=fm(d2,w,y);kick<p,n>(x,y,u,w,ph.si[1],ph.co[1],h*w0,g,beta);x=fm(d2,u,x);y=fm(d2,w,y);kick<p,n>(x,y,u,w,ph.si[2],ph.co[2],h*w1,g,beta);x=fm(d1,u,x);y=fm(d1,w,y);
 V bx=fm(v(h/3),ou,ox),by=fm(v(h/3),ow,oy),cx=fm(v(-h/3),u,x),cy=fm(v(-h/3),w,y);V r1=fm(bx,bx,mul(by,by)),r2=fm(cx,cx,mul(cy,cy)),r3=fm(x,x,mul(y,y));unsigned cand=live&(_mm512_cmp_pd_mask(r1,v(threshold2),_CMP_NLT_UQ)|_mm512_cmp_pd_mask(r2,v(threshold2),_CMP_NLT_UQ)|_mm512_cmp_pd_mask(r3,v(threshold2),_CMP_NLT_UQ));if(cand){alignas(64) double xx[8],yy[8],bb[8],dd[8],cc[8],ee[8],oo[8],pp[8];_mm512_store_pd(xx,x);_mm512_store_pd(yy,y);_mm512_store_pd(bb,bx);_mm512_store_pd(dd,by);_mm512_store_pd(cc,cx);_mm512_store_pd(ee,cy);_mm512_store_pd(oo,ox);_mm512_store_pd(pp,oy);for(int a=0;a<8;a++)if(cand&(1<<a)){double t;if(!std::isfinite(xx[a])||!std::isfinite(yy[a])||!std::isfinite(cc[a])||!std::isfinite(ee[a])){results[k+a]={double(it)/steps,3};live&=~(1u<<a);}else if(outside(oo[a],pp[a],bb[a],dd[a],cc[a],ee[a],xx[a],yy[a],0,1,18,t)){results[k+a]={(it+t)/steps,0};live&=~(1u<<a);}}x=_mm512_maskz_mov_pd(live,x);y=_mm512_maskz_mov_pd(live,y);u=_mm512_maskz_mov_pd(live,u);w=_mm512_maskz_mov_pd(live,w);}
 }
}}
void dispatch(Job j,Result*r){if(j.p==2&&j.n==6)run<2,6>(j,r);else if(j.p==3&&j.n==7)run<3,7>(j,r);else if(j.p==5&&j.n==9)run<5,9>(j,r);else if(j.p==3&&j.n==4)run<3,4>(j,r);else if(j.p==4&&j.n==8)run<4,8>(j,r);else if(j.p==4&&j.n==12)run<4,12>(j,r);else abort();}
int main(int argc,char**argv){if(argc<5)return 1;steps=atoi(argv[1]);h=2*pi/steps;std::ifstream st(argv[2]);Init a;while(st>>a.x>>a.y>>a.u>>a.w)starts.push_back(a);if(starts.size()%8||starts.empty())return 2;std::ifstream jf(argv[3]);std::vector<Job> jobs;Job j;while(jf>>j.p>>j.n>>j.s>>j.b)jobs.push_back(j);for(int i=0;i<steps;i++){Phase q;double t=i*h;double c[3]={w1/2,.5,1-w1/2};for(int l=0;l<3;l++){q.si[l]=sin(t+c[l]*h);q.co[l]=cos(t+c[l]*h);}phases.push_back(q);}std::string prefix=argv[4];
#pragma omp parallel for schedule(dynamic,1) num_threads(4)
for(size_t i=0;i<jobs.size();i++){auto j=jobs[i];std::vector<Result> r(starts.size());dispatch(j,r.data());char name[256];snprintf(name,sizeof(name),"%s/%d_%d_%d_%d.csv",prefix.c_str(),j.p,j.n,j.s,j.b);FILE*f=fopen(name,"w");if(!f)abort();fprintf(f,"id,status,exit_rf\n");int kept=0,err=0;for(size_t k=0;k<r.size();k++){fprintf(f,"%zu,%d,%.10f\n",k,r[k].status,r[k].time);kept+=(r[k].status==1);err+=(r[k].status==3);}fclose(f);
#pragma omp critical
{printf("%zu/%zu %d %d %d %d %d %d\n",i+1,jobs.size(),j.p,j.n,j.s,j.b,kept,err);fflush(stdout);}}
}
