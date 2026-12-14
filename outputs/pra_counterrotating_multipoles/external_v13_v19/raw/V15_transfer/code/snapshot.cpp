#include <immintrin.h>
#include <omp.h>
#include <cmath>
#include <complex>
#include <vector>
#include <fstream>
#include <cstdio>
#include <string>
#include <array>
#include <limits>
using V=double __attribute__((vector_size(64)));using Z=std::complex<double>;struct C{V x,y;};inline V s(double x){V a{};for(int i=0;i<8;i++)a[i]=x;return a;}
inline unsigned mask_out(V a,V b,V c){
#ifdef __AVX512F__
 return _mm512_cmp_pd_mask((__m512d)a,_mm512_set1_pd(1),_CMP_NLT_UQ)|_mm512_cmp_pd_mask((__m512d)b,_mm512_set1_pd(1),_CMP_NLT_UQ)|_mm512_cmp_pd_mask((__m512d)c,_mm512_set1_pd(1),_CMP_NLT_UQ);
#else
 unsigned r=0;for(int i=0;i<8;i++)if(!(a[i]<1)||!(b[i]<1)||!(c[i]<1))r|=1u<<i;return r;
#endif
}inline C operator+(C a,C b){return {a.x+b.x,a.y+b.y};}inline C operator*(C a,C b){return {a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};}inline C operator*(C a,double b){return {a.x*b,a.y*b};}struct Term{int k;Z f,g;};struct Job{int id;double g,e,phase;std::vector<Term> t;};struct Co{double re,im;int k;};using Phase=std::vector<Co>;const double w=1.3512071919596578,w0=-1.7024143839193153;struct Start{double x,y,u,v;};struct Result{int status;double time;};std::vector<Start> starts;
inline C power(C z,int k){C a{s(1),s(0)};while(k){if(k&1)a=a*z;k>>=1;if(k)z=z*z;}return a;}
inline C force(C z,const Phase& p){int last=p.back().k; C a{s(p.back().re),s(p.back().im)};for(int j=(int)p.size()-2;j>=0;--j){a=a*power(z,last-p[j].k)+C{s(p[j].re),s(p[j].im)};last=p[j].k;}a=a*power(z,last);return {-a.x,a.y};}
inline double norm(double x,double y){return x*x+y*y;}
bool hit(double x,double y,double bx,double by,double cx,double cy,double ex,double ey,int d,double l,double r,double& t){if(norm(x,y)>=1){t=l;return true;}if(norm(bx,by)<1&&norm(cx,cy)<1&&norm(ex,ey)<1)return false;if(!d){if(norm(ex,ey)>=1){t=r;return true;}return false;}double a=(x+bx)/2,b=(y+by)/2,c=(bx+cx)/2,f=(by+cy)/2,g=(cx+ex)/2,h=(cy+ey)/2,i=(a+c)/2,j=(b+f)/2,k=(c+g)/2,m=(f+h)/2,n=(i+k)/2,o=(j+m)/2,mid=(l+r)/2;return hit(x,y,a,b,i,j,n,o,d-1,l,mid,t)||hit(n,o,k,m,g,h,ex,ey,d-1,mid,r,t);}
void run(Job J,int steps,int periods,const std::string& path){double h=2*M_PI/steps;std::vector<Phase> phases(3*steps);for(int i=0;i<steps;i++)for(int l=0;l<3;l++){double t=J.phase+h*(i+(l==0?w/2:l==1?.5:1-w/2));Z e=std::polar(1.,t);for(auto a:J.t){Z d=a.f*conj(e)+a.g*e;phases[3*i+l].push_back({d.real(),d.imag(),a.k-1});}}
 std::vector<int> times; for(int i=0;i<=32;i++) times.push_back(i); for(int i: {64,128,256,512}) {times.push_back(i);times.push_back(i+1);} times.push_back(periods); const int ns=times.size(); std::vector<float> snap(starts.size()*ns*4,std::numeric_limits<float>::quiet_NaN()); std::vector<Result> r(starts.size());Z ep=std::polar(1.,J.phase);for(size_t k=0;k<starts.size();k+=8){C z{},u{};unsigned live=255;for(int a=0;a<8;a++){auto t=starts[k+a];Z zz(t.x,t.y),vv=J.g*sqrt(J.e)*Z(t.u,t.v),d=0,dd=0,dt=0;for(auto q:J.t){auto f=q.f*conj(ep),g=q.g*ep;d+=(f+g)*pow(zz,q.k-1);dd+=double(q.k-1)*(f+g)*pow(zz,q.k-2);dt+=Z(0,1)*(g-f)*pow(zz,q.k-1);}Z lab=zz+conj(d),vel=vv+conj(dd*vv+dt);r[k+a]={1,double(periods)};if(abs(lab)>=1){r[k+a]={2,0};live&=~(1u<<a);lab=vel=0;}z.x[a]=lab.real();z.y[a]=lab.imag();u.x[a]=vel.real();u.y[a]=vel.imag();}
 auto save=[&](int j){for(int a=0;a<8;a++)if(live&(1u<<a)){size_t o=((k+a)*ns+j)*4;snap[o]=z.x[a];snap[o+1]=z.y[a];snap[o+2]=u.x[a];snap[o+3]=u.y[a];}}; save(0);int next=1;
 for(int it=0;it<periods*steps&&live;it++){C oz=z,ou=u;int i=3*(it%steps);z=z+u*(h*w/2);u=u+force(z,phases[i])*(h*w);z=z+u*(h*(w+w0)/2);u=u+force(z,phases[i+1])*(h*w0);z=z+u*(h*(w+w0)/2);u=u+force(z,phases[i+2])*(h*w);z=z+u*(h*w/2);C b=oz+ou*(h/3),c=z+u*(-h/3);V b2=b.x*b.x+b.y*b.y,c2=c.x*c.x+c.y*c.y,z2=z.x*z.x+z.y*z.y;unsigned cand=live&mask_out(b2,c2,z2);if(cand){for(int a=0;a<8;a++)if(cand&(1<<a)){double t;if(!std::isfinite(z2[a])||!std::isfinite(c2[a])){r[k+a]={3,double(it)/steps};live&=~(1u<<a);}else if(hit(oz.x[a],oz.y[a],b.x[a],b.y[a],c.x[a],c.y[a],z.x[a],z.y[a],18,0,1,t)){r[k+a]={0,(it+t)/steps};live&=~(1u<<a);}}for(int a=0;a<8;a++)if(!(live&(1<<a)))z.x[a]=z.y[a]=u.x[a]=u.y[a]=0;} if(next<ns && it+1==times[next]*steps){save(next);next++;}}
 }
 std::ofstream binary(path+"/"+std::to_string(J.id)+".bin",std::ios::binary);binary.write(reinterpret_cast<char*>(snap.data()),snap.size()*sizeof(float));
 std::ofstream out(path+"/"+std::to_string(J.id)+".csv");out.precision(17);out<<"id,status,exit_rf\n";int kept=0,err=0;for(size_t k=0;k<r.size();k++){out<<k<<","<<r[k].status<<","<<r[k].time<<"\n";kept+=r[k].status==1;err+=r[k].status==3;}printf("%d %d %d\n",J.id,kept,err);fflush(stdout);
}
int main(int argc,char**argv){int steps=atoi(argv[1]),periods=atoi(argv[2]);std::ifstream st(argv[3]),jf(argv[4]);Start a;while(st>>a.x>>a.y>>a.u>>a.v)starts.push_back(a);std::vector<Job> jobs;Job j;int n;while(jf>>j.id>>j.g>>j.e>>j.phase>>n){j.t.clear();for(int i=0;i<n;i++){int k;double a,b,c,d;jf>>k>>a>>b>>c>>d;j.t.push_back({k,Z(a,b),Z(c,d)});}jobs.push_back(j);}
#pragma omp parallel for schedule(dynamic,1) num_threads(4)
for(size_t i=0;i<jobs.size();i++)run(jobs[i],steps,periods,argv[5]);}
