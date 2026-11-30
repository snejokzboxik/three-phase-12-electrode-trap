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
#include <sstream>
using V=double __attribute__((vector_size(64)));
const int B=8;struct C{V x,y;};inline C operator+(C a,C b){return {a.x+b.x,a.y+b.y};}inline C operator*(C a,C b){return {a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};}inline C operator*(C a,double h){return {a.x*h,a.y*h};}
struct P{double r[11],i[11];};struct Block{C z,v;V peak;double exit[B];int status[B];};
const double rs[]={.5413395699434834,.17834938162715697,0,.001179327977600786,.005580520114895508,0,-.0003949022546076951,.0001691292350814999,0,-.000038827556171052964,-8.724684060872068e-7};
const double rc[]={.5413395699434994,-.17834938162710576,0,.0011793279772291942,-.005580520112995042,0,-.0003949022539326808,-.0001691292338805335,0,-.000038827552551479357,8.724625591962151e-7};
const double ds[]={.6759840978648081,.00979482702576701,-.0001704191194963501,-.0000483310287756715};
inline V splat(double a){return (V)_mm512_set1_pd(a);}
inline C coef(const P&p,int j){return {splat(p.r[j]),splat(p.i[j])};}
template<int M> inline C force(C z,const P&p){C z2=z*z,z3=z2*z,z4=z2*z2,a;
if constexpr(M==2){C z6=z3*z3,z12=z6*z6; a=coef(p,3);for(int j=2;j>=0;--j)a=a*z12+coef(p,j);a=a*(z4*z);}
else{a=coef(p,10);for(int j=9;j>=0;--j)a=a*z4+coef(p,j);a=a*z3;}
return {-a.x,a.y};}
template<int M> void advance(Block& b,const std::vector<P>&p,int steps,int from,int to){double h=2*M_PI/steps,w=1/(2-std::cbrt(2.)),w0=1-2*w;unsigned active=0;for(int j=0;j<B;j++)if(!b.status[j])active|=1<<j;else b.z.x[j]=b.z.y[j]=b.v.x[j]=b.v.y[j]=0;if(!active)return;
C z=b.z,v=b.v; V peak=b.peak;double ha=h*w/2,hb=h*(w+w0)/2,hk=h*w,hk0=h*w0;
for(int t=from;t<to;t++)for(int s=0;s<steps;s++){
z=z+v*ha;v=v+force<M>(z,p[3*s])*hk;z=z+v*hb;v=v+force<M>(z,p[3*s+1])*hk0;z=z+v*hb;v=v+force<M>(z,p[3*s+2])*hk;z=z+v*ha;
V r=z.x*z.x+z.y*z.y;peak=(V)_mm512_max_pd((__m512d)peak,(__m512d)r);unsigned bad=active&_mm512_cmp_pd_mask((__m512d)r,_mm512_set1_pd(1),_CMP_NLT_UQ);if(bad){for(int j=0;j<B;j++)if(bad&(1<<j)){b.status[j]=std::isfinite(r[j])?1:2;b.exit[j]=t+(s+1.)/steps;z.x[j]=z.y[j]=v.x[j]=v.y[j]=0;}active&=~bad;if(!active){b.z=z;b.v=v;b.peak=peak;return;}}
}b.z=z;b.v=v;b.peak=peak;}
int main(int argc,char**argv){int steps=atoi(argv[1]),end=atoi(argv[2]),n=atoi(argv[4]),nb=n/B;bool matched=std::string(argv[3])=="matched";double init[2048][4];FILE*f=fopen("starts.bin","rb");if(!f||fread(init,sizeof(double),8192,f)!=8192)return 2;fclose(f);std::vector<Block>a(3*nb);std::vector<P>p[3];double h=2*M_PI/steps,w=1/(2-std::cbrt(2.)),w0=1-2*w,volts[]={250.,matched?353.5533906:250.,matched?755.6575063:250.};
for(int m=0;m<3;m++){double K=1.602176634e-19*volts[m]/(100000*1.6605390666e-27*.008*.008*pow(2*M_PI*1e5,2));p[m].resize(3*steps);for(int s=0;s<steps;s++)for(int j=0;j<3;j++){double offs[]={w/2,w+w0/2,w+w0+w/2};double t=h*(s+offs[j]);auto& b=p[m][3*s+j];for(int q=0;q<11;q++){b.r[q]=m==2?0:K*4*(q+1)*rs[q]*sin(t);b.i[q]=m==0?K*4*(q+1)*rc[q]*cos(t):0;}if(m==2)for(int q=0;q<4;q++)b.r[q]=K*(6+12*q)*ds[q]*sin(t);}
for(int k=0;k<nb;k++){auto&b=a[m*nb+k];for(int j=0;j<B;j++){int i=k*B+j,ix=(i/(n/8))*256+i%(n/8);b.z.x[j]=init[ix][0];b.z.y[j]=init[ix][1];b.v.x[j]=init[ix][2];b.v.y[j]=init[ix][3];b.peak[j]=b.z.x[j]*b.z.x[j]+b.z.y[j]*b.z.y[j];b.exit[j]=-1;b.status[j]=0;}}}
int from=argc>5?atoi(argv[5]):0;double t0=omp_get_wtime();std::string prefix=std::string(argv[3])+"_simd_s"+std::to_string(steps)+"_n"+std::to_string(n)+"_N";
if(from){std::ifstream in(prefix+std::to_string(from)+".csv");std::string line;std::getline(in,line);int seen=0;while(std::getline(in,line)){std::stringstream ss(line);std::string x;std::vector<std::string> v;while(std::getline(ss,x,','))v.push_back(x);if(v.size()!=10)return 3;int model=v[0]=="R"?0:v[0]=="S"?1:2, ix=std::stoi(v[1]),i=(ix/256)*(n/8)+ix%256,k=i/B,j=i%B;if(i>=n)return 4;auto &b=a[model*nb+k];b.exit[j]=std::stod(v[3]);b.status[j]=std::stoi(v[4]);b.peak[j]=std::pow(std::stod(v[5]),2);b.z.x[j]=std::stod(v[6]);b.z.y[j]=std::stod(v[7]);b.v.x[j]=std::stod(v[8]);b.v.y[j]=std::stod(v[9]);seen++;}if(seen!=3*n)return 5;}
for(int to:{1000,3000,10000,30000,100000,300000,1000000}){if(to<=from)continue;if(to>end)break;
#pragma omp parallel for schedule(dynamic,1) num_threads(4)
for(int k=0;k<3*nb;k++){int m=k/nb;if(m==0)advance<0>(a[k],p[0],steps,from,to);else if(m==1)advance<1>(a[k],p[1],steps,from,to);else advance<2>(a[k],p[2],steps,from,to);}
std::string name=prefix+std::to_string(to)+".csv";std::ofstream o(name+".tmp");o<<"scheme,id,replicate,exit_rf,status,max_r_over_aperture,x_R,y_R,vx_Romega,vy_Romega\n"<<std::setprecision(17);int cnt[3]={0,0,0};for(int m=0;m<3;m++)for(int k=0;k<nb;k++){auto&b=a[m*nb+k];for(int j=0;j<B;j++){int i=k*B+j,ix=(i/(n/8))*256+i%(n/8);cnt[m]+=b.status[j]==0;o<<"RSD"[m]<<','<<ix<<','<<ix/256<<','<<b.exit[j]<<','<<b.status[j]<<','<<sqrt(b.peak[j])<<','<<b.z.x[j]<<','<<b.z.y[j]<<','<<b.v.x[j]<<','<<b.v.y[j]<<'\n';}}o.close();rename((name+".tmp").c_str(),name.c_str());printf("%s%d R=%d S=%d D=%d elapsed=%.2f\n",prefix.c_str(),to,cnt[0],cnt[1],cnt[2],omp_get_wtime()-t0);fflush(stdout);from=to;}
}
