#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <string>
#include <algorithm>
using V=double __attribute__((vector_size(64)));
const int B=8;struct C{V x,y;};inline C operator+(C a,C b){return {a.x+b.x,a.y+b.y};}inline C operator*(C a,C b){return {a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};}inline C operator*(C a,double h){return {a.x*h,a.y*h};}
struct P{double r[24],i[24];};struct Block{C z,v;V peak;double exit[B];int status[B];};
const double rs[]={.5413395699434834,.17834938162715697,0,.001179327977600786,.005580520114895508,0,-.0003949022546076951,.0001691292350814999,0,-.000038827556171052964,-8.724684060872068e-7};
const double rc[]={.5413395699434994,-.17834938162710576,0,.0011793279772291942,-.005580520112995042,0,-.0003949022539326808,-.0001691292338805335,0,-.000038827552551479357,8.724625591962151e-7};
const double ds[]={.6759840978648081,.00979482702576701,-.0001704191194963501,-.0000483310287756715};
inline V splat(double a){return (V)_mm512_set1_pd(a);}
inline C coef(const P&p,int j){return {splat(p.r[j]),splat(p.i[j])};}
template<int M> inline C force(C z,const P&p){C z2=z*z,z3=z2*z,z4=z2*z2,a;
if constexpr(M==2){C z6=z3*z3,z12=z6*z6; a=coef(p,3);for(int j=2;j>=0;--j)a=a*z12+coef(p,j);a=a*(z4*z);}
else{a=coef(p,23);for(int j=22;j>=0;--j)a=a*z4+coef(p,j);a=a*z3;}
return {-a.x,a.y};}
template<int M> void advance(Block& b,const std::vector<P>&p,int steps,int from,int to){double h=2*M_PI/steps,w=1/(2-std::cbrt(2.)),w0=1-2*w;unsigned active=0;for(int j=0;j<B;j++)if(!b.status[j])active|=1<<j;else b.z.x[j]=b.z.y[j]=b.v.x[j]=b.v.y[j]=0;if(!active)return;
C z=b.z,v=b.v; V peak=b.peak;double ha=h*w/2,hb=h*(w+w0)/2,hk=h*w,hk0=h*w0;
for(int t=from;t<to;t++)for(int s=0;s<steps;s++){
z=z+v*ha;v=v+force<M>(z,p[3*s])*hk;z=z+v*hb;v=v+force<M>(z,p[3*s+1])*hk0;z=z+v*hb;v=v+force<M>(z,p[3*s+2])*hk;z=z+v*ha;
V r=z.x*z.x+z.y*z.y;peak=(V)_mm512_max_pd((__m512d)peak,(__m512d)r);unsigned bad=active&_mm512_cmp_pd_mask((__m512d)r,_mm512_set1_pd(1),_CMP_NLT_UQ);if(bad){for(int j=0;j<B;j++)if(bad&(1<<j)){b.status[j]=std::isfinite(r[j])?1:2;b.exit[j]=t+(s+1.)/steps;z.x[j]=z.y[j]=v.x[j]=v.y[j]=0;}active&=~bad;if(!active){b.z=z;b.v=v;b.peak=peak;return;}}
}b.z=z;b.v=v;b.peak=peak;}
int main(int argc,char**argv){int steps=atoi(argv[1]),end=1000,n=1024,nb=n/B,lo=atoi(argv[2]),hi=atoi(argv[3]);double init[1024][4];FILE*f=fopen("starts.bin","rb");if(fread(init,sizeof(double),4096,f)!=4096)return 2;fclose(f);FILE*g=fopen("cases.bin","rb");double coeff[51];fseek(g,lo*51*sizeof(double),SEEK_SET);std::ofstream o("rf_"+std::to_string(steps)+"_"+std::to_string(lo)+"_"+std::to_string(hi)+".csv");o<<"case,id,exit_rf,status,max_r\n"<<std::setprecision(17);double t0=omp_get_wtime();for(int m=lo;m<hi;m++){if(fread(coeff,sizeof(double),51,g)!=51)return 2;std::vector<Block>a(nb);std::vector<P>p(3*steps);double h=2*M_PI/steps,w=1/(2-std::cbrt(2.)),w0=1-2*w;
for(int s=0;s<steps;s++)for(int j=0;j<3;j++){double offs[]={w/2,w+w0/2,w+w0+w/2};double t=h*(s+offs[j]);auto& b=p[3*s+j];for(int q=0;q<24;q++){int order=coeff[50]?6+12*q:4*(q+1);b.r[q]=coeff[0]*order*coeff[1+q]*sin(t);b.i[q]=coeff[0]*order*coeff[25+q]*cos(t);}}
for(int k=0;k<nb;k++)for(int j=0;j<B;j++){auto&b=a[k];int i=k*B+j;b.z.x[j]=init[i][0];b.z.y[j]=init[i][1];b.v.x[j]=init[i][2]*coeff[49];b.v.y[j]=init[i][3]*coeff[49];b.peak[j]=b.z.x[j]*b.z.x[j]+b.z.y[j]*b.z.y[j];b.exit[j]=-1;b.status[j]=0;}
#pragma omp parallel for schedule(dynamic,1) num_threads(4)
for(int k=0;k<nb;k++){if(coeff[50])advance<2>(a[k],p,steps,0,end);else advance<0>(a[k],p,steps,0,end);}int cnt=0;for(int k=0;k<nb;k++)for(int j=0;j<B;j++){auto&b=a[k];cnt+=b.status[j]==0;o<<m<<','<<k*B+j<<','<<b.exit[j]<<','<<b.status[j]<<','<<sqrt(b.peak[j])<<'\n';}o.flush();printf("case %d retained %d elapsed %.2f\n",m,cnt,omp_get_wtime()-t0);fflush(stdout);}fclose(g);}
