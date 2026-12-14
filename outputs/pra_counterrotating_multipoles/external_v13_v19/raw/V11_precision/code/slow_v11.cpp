#include <cmath>
#include <complex>
#include <vector>
#include <fstream>
#include <string>
#include <iostream>
#include <array>
#include <algorithm>
#include <chrono>
#include <omp.h>
using Z=std::complex<double>;const Z I(0,1);struct Term{int k;Z f,g;};struct Job{int id;double g,e,phase;std::vector<Term> t;};struct Start{double x,y,u,v;};struct Eval{Z f,g,df,dg;};inline Z powi(Z z,int k){Z a=1.;while(k){if(k&1)a*=z;k>>=1;if(k)z*=z;}return a;}inline Eval eval(Z z,const Job&j){Eval a{};for(auto t:j.t){Z p=powi(z,t.k-2),q=p*z;a.f+=t.f*q;a.g+=t.g*q;a.df+=double(t.k-1)*t.f*p;a.dg+=double(t.k-1)*t.g*p;}return a;}inline Z acc(Eval a){return -conj(a.df*conj(a.f)+a.dg*conj(a.g));}
std::vector<double> crit;std::array<std::vector<Z>,5> ph;
inline bool floq(Eval e){double a=abs(e.df),b=abs(e.dg),c=a+b;if(c<.24999)return true;if(c>.4541)return false;double u=100*std::abs(a-b)/c;int k=std::min(99,(int)u);return c<=crit[k]+(u-k)*(crit[k+1]-crit[k]);}
// Fourier coefficients of xi1+xi2. xi2: second harmonic position term and velocity-dependent first harmonic.
struct Envelope{Z a,b,c,d;};inline Envelope env(Eval e,Z v,bool higher){Envelope q{conj(e.f),conj(e.g),0.,0.};if(higher){q.a+=2.*I*conj(e.df*v);q.b-=2.*I*conj(e.dg*v);q.c=.25*conj(e.df)*e.g;q.d=.25*conj(e.dg)*e.f;}return q;}
inline Z pos(Envelope q,Z p){return q.a*p+q.b*conj(p)+q.c*p*p+q.d*conj(p*p);}inline Z dt(Envelope q,Z p){return I*(q.a*p-q.b*conj(p)+2.*q.c*p*p-2.*q.d*conj(p*p));}
// Enclosure based on sample max and global second derivative bound of |z+xi|^2.
// Near threshold refine 16 to 256 phases; last level flags unresolved rather than pretending exact.
inline int envelope(Z z,Envelope q){double m1=abs(q.a)+abs(q.b),m2=abs(q.c)+abs(q.d),r=abs(z);if(r+m1+m2<1)return 1;if(r>=1)return 0;double B=2*(std::pow(m1+2*m2,2)+(r+m1+m2)*(m1+4*m2));for(auto& phases:ph){double a=0;for(auto p:phases){a=std::max(a,norm(z+pos(q,p)));if(a>=1)return 0;}double h=2*M_PI/phases.size();if(a+B*h*h/8<1)return 1;}return -1;}
// Corrected initial slow state for IDENTICAL laboratory start from V10. The map is kept through second order in small g, V=O(g).
inline std::pair<Z,Z> labmap(Z z,Z v,Eval e,Z p,bool higher){auto q=env(e,v,higher);Z d1=conj((e.df*conj(p)+e.dg*p)*v);return {z+pos(q,p),v+dt(q,p)+d1};}
bool invert(Z lab,Z vl,Z &z,Z &v,const Job&j,Z p){for(int i=0;i<60;i++){auto a=labmap(z,v,eval(z,j),p,true);Z dz=lab-a.first,dv=vl-a.second;if(abs(dz)+abs(dv)<1e-12)return true;z+=.55*dz;v+=.55*dv;if(!std::isfinite(abs(z))||abs(z)>2||abs(v)>3)return false;}return false;}
// symmetric drift-kick-rotation-kick-drift; velocity rotation is exact for frozen position.
inline void step(Z &z,Z &v,double h,const Job&j,bool higher){z+=.5*h*v;auto e=eval(z,j);Z a=acc(e);v+=.5*h*a;if(higher){double w=2*(norm(e.df)-norm(e.dg));v*=std::polar(1.,h*w);}v+=.5*h*a;z+=.5*h*v;}
int main(int argc,char**argv){int steps=atoi(argv[1]),periods=atoi(argv[2]);double h=2*M_PI/steps;std::ifstream st(argv[3]),jf(argv[4]),ft(argv[6]);double r,c;while(ft>>r>>c)crit.push_back(c);if(crit.size()!=101)return 2;for(int k=0;k<5;k++)for(int l=0;l<(16<<k);l++)ph[k].push_back(std::polar(1.,2*M_PI*l/(16<<k)));Start a;std::vector<Start> starts;while(st>>a.x>>a.y>>a.u>>a.v)starts.push_back(a);std::vector<Job> jobs;Job j;int n;while(jf>>j.id>>j.g>>j.e>>j.phase>>n){j.t.clear();for(int i=0;i<n;i++){int k;double a,b,c,d;jf>>k>>a>>b>>c>>d;j.t.push_back({k,Z(a,b),Z(c,d)});}jobs.push_back(j);}
#pragma omp parallel for schedule(dynamic,1) num_threads(4)
for(size_t m=0;m<jobs.size();m++){auto j=jobs[m];auto t0=std::chrono::steady_clock::now();std::ofstream o(std::string(argv[5])+"/"+std::to_string(j.id)+".csv");o<<"id,V10slow,ellipse_chi,ellipse_floq,ellipse_only,higher_chi,higher_floq,higher_only,invert_fail,ambiguous_checks,energy_error0,energy_error1\n";Z p=std::polar(1.,j.phase);for(size_t i=0;i<starts.size();i++){auto a=starts[i];Z z0(a.x,a.y),v0=j.g*sqrt(j.e)*Z(a.u,a.v);auto lab=labmap(z0,v0,eval(z0,j),p,false);int live[7]={1,1,1,1,1,1,1};int ambiguous=0;bool fail=false;double err[2]={0,0};if(abs(lab.first)>=1){for(auto &a:live)a=0;}else for(int order=0;order<2;order++){Z z=z0,v=v0;if(order&&!invert(lab.first,lab.second,z,v,j,p)){fail=true;for(int k=4;k<7;k++)live[k]=-1;continue;}int l0=order?4:0,l1=order?7:4;auto e=eval(z,j);double H0=norm(v)+norm(e.f)+norm(e.g);for(int l=0;l<=periods*steps;l++){if(!std::isfinite(abs(z))||!std::isfinite(abs(v))){for(int k=l0;k<l1;k++)if(live[k])live[k]=-1;break;}double rr=abs(z),mu=abs(e.f)+abs(e.g),chi=abs(e.df)+abs(e.dg);if(rr>=1){for(int k=l0;k<l1;k++)live[k]=0;break;}if(!order&&live[0]&&(rr+mu>=1||chi>.244))live[0]=0;int en=envelope(z,env(e,v,order));if(en<=0){for(int k=l0+(order?0:1);k<l1;k++)if(live[k])live[k]=(en==0?0:-1);if(en<0)ambiguous++;}if(chi>.244)live[order?4:1]=0;if(!floq(e))live[order?5:2]=0;err[order]=std::max(err[order],std::abs(norm(v)+norm(e.f)+norm(e.g)-H0)/(j.g*j.g));bool any=false;for(int k=l0;k<l1;k++)if(live[k]!=0)any=true;if(!any||l==periods*steps)break;step(z,v,h,j,order);e=eval(z,j);}}
o<<i;for(auto a:live)o<<","<<a;o<<","<<fail<<","<<ambiguous<<","<<err[0]<<","<<err[1]<<"\n";}std::cout<<j.id<<" "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()<<std::endl;}
}
