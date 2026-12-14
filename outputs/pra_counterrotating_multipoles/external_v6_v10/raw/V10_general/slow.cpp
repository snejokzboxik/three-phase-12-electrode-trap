#include <cmath>
#include <complex>
#include <vector>
#include <fstream>
#include <string>
#include <iostream>
#include <omp.h>
using Z=std::complex<double>;struct Term{int k;Z f,g;};struct Job{int id;double g,e,phase;std::vector<Term> t;};struct Start{double x,y,u,v;};struct Eval{Z f,g,df,dg;};inline Z powi(Z z,int k){Z a=1.;while(k){if(k&1)a*=z;k>>=1;if(k)z*=z;}return a;}inline Eval eval(Z z,const Job&j){Eval a{};for(auto t:j.t){Z p=powi(z,t.k-2),q=p*z;a.f+=t.f*q;a.g+=t.g*q;a.df+=double(t.k-1)*t.f*p;a.dg+=double(t.k-1)*t.g*p;}return a;}inline Z acc(Eval a){return -conj(a.df*conj(a.f)+a.dg*conj(a.g));}
int main(int argc,char**argv){int steps=atoi(argv[1]),periods=atoi(argv[2]);double h=2*M_PI/steps;std::ifstream st(argv[3]),jf(argv[4]);Start a;std::vector<Start> starts;while(st>>a.x>>a.y>>a.u>>a.v)starts.push_back(a);std::vector<Job> jobs;Job j;int n;while(jf>>j.id>>j.g>>j.e>>j.phase>>n){j.t.clear();for(int i=0;i<n;i++){int k;double a,b,c,d;jf>>k>>a>>b>>c>>d;j.t.push_back({k,Z(a,b),Z(c,d)});}if(j.id>=80)jobs.push_back(j);}
#pragma omp parallel for schedule(dynamic,1) num_threads(4)
for(size_t m=0;m<jobs.size();m++){auto j=jobs[m];std::ofstream o(std::string(argv[5])+"/"+std::to_string(j.id)+".csv");o<<"id,slow0,slowmu,slowfull,lab,labchi,max_energy_rel\n";std::vector<Z> phases;for(int l=0;l<steps;l++)phases.push_back(std::polar(1.,j.phase+h*l));for(size_t i=0;i<starts.size();i++){auto a=starts[i];Z z(a.x,a.y),v=j.g*sqrt(j.e)*Z(a.u,a.v);auto e=eval(z,j);double H0=norm(v)+norm(e.f)+norm(e.g),maxerr=0;bool live[5]={1,1,1,1,1};for(int l=0;l<=periods*steps;l++){double rr=abs(z),mu=abs(e.f)+abs(e.g),chi=abs(e.df)+abs(e.dg);auto ep=phases[l%steps];double lab=abs(z+conj(e.f*conj(ep)+e.g*ep));if(rr>=1){for(auto &a:live)a=false;break;}if(rr+mu>=1)live[1]=live[2]=false;if(chi>.244)live[2]=live[4]=false;if(lab>=1)live[3]=live[4]=false;maxerr=std::max(maxerr,std::abs(norm(v)+norm(e.f)+norm(e.g)-H0)/(j.g*j.g));if(l==periods*steps)break;v+=h/2*acc(e);z+=h*v;e=eval(z,j);v+=h/2*acc(e);}
o<<i;for(auto a:live)o<<","<<a;o<<","<<maxerr<<"\n";}}
}
