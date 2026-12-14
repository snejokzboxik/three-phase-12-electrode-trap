// Stage D central averaged dynamics, slow time sigma=g*tau, state (X,u).
// DOP853 numerical tableau: SciPy BSD-3-Clause, same frozen header as RF.
// M3 events use the dense centre polynomial AND the actual fast phase.
// Convex-hull and Lipschitz bounds prune intervals; no coarse phase sampling.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include "dop853_table.h"
using V=std::array<double,4>;
using B=std::array<std::array<double,2>,8>;
constexpr double PI2=6.283185307179586476925286766559;
struct Result {
 int centre_status,m3_status; long long steps,nfev,event_nodes;
 double centre_exit_rf,m3_exit_rf,reached_rf,max_energy_error,max_j_error,max_map_bound;
 double final_state[4];
};
struct Force {
 int p,n;double beta;long long calls=0;
 V operator()(double, const V& y){
  ++calls;double r2=y[0]*y[0]+y[1]*y[1];
  double k=(p-1)*std::pow(r2,p-2)+(beta==0?0:(n-1)*beta*beta*std::pow(r2,n-2));
  return {y[2],y[3],-k*y[0],-k*y[1]};
 }
};
static V dense(const V& old,const V F[7],double x){
 V y{};for(int i=0;i<7;++i)for(int j=0;j<4;++j)y[j]=(y[j]+F[6-i][j])*(i%2==0?x:1-x);
 for(int j=0;j<4;++j)y[j]+=old[j];return y;
}
static B bernstein(const V& old,const V F[7]){
 B b{},next{};
 for(int it=0;it<7;++it){int n=it;
  for(int k=0;k<=n;++k)for(int j=0;j<2;++j)b[k][j]+=F[6-it][j];next={};
  for(int k=0;k<=n;++k)for(int j=0;j<2;++j){
   if(it%2==0)next[k+1][j]=b[k][j]*double(k+1)/(n+1);
   else next[k][j]=b[k][j]*(1.-double(k)/(n+1));
  }b=next;
 }for(auto &row:b){row[0]+=old[0];row[1]+=old[1];}return b;
}
static void split(const B& b,B& a,B& c){
 B work=b;a[0]=work[0];c[7]=work[7];
 for(int n=7;n>0;--n){for(int i=0;i<n;++i)for(int j=0;j<2;++j)work[i][j]=.5*(work[i][j]+work[i+1][j]);a[8-n]=work[0];c[n-1]=work[n-1];}
}
static double norm(double x,double y){return std::hypot(x,y);}
struct Event {
 int p,n;double beta,g,phase,t,h;const V& old;const V* F;
 long long nodes=0;double max_map=0;
 double value(double s,bool lab){
  V y=dense(old,F,s);double x=y[0],z=y[1];
  if(lab){
   std::complex<double> q(x,z);
   double angle=std::remainder((t+h*s)/g+phase,PI2);
   auto d=std::complex<double>(std::sin(angle),std::cos(angle))*std::pow(q,p-1);
   if(beta)d+=beta*std::complex<double>(std::sin(angle),-std::cos(angle))*std::pow(q,n-1);
   x+=g*d.real();z-=g*d.imag();
  }return norm(x,z)-1.;
 }
 // 0 no crossing, 1 crossing, -1 unresolved grazing/precision, -2 map bound.
 int search(const B& b,double lo,double hi,int depth,bool lab,double& left,double& right){
  if(++nodes>100000)return -1;
  double rmax=0,speed=0,acc=0,width=h*(hi-lo);
  for(const auto& row:b)rmax=std::max(rmax,norm(row[0],row[1]));
  for(int i=0;i<7;++i)speed=std::max(speed,7*norm(b[i+1][0]-b[i][0],b[i+1][1]-b[i][1])/(h*(hi-lo)));
  for(int i=0;i<6;++i)acc=std::max(acc,42*norm(b[i+2][0]-2*b[i+1][0]+b[i][0],b[i+2][1]-2*b[i+1][1]+b[i][1])/(width*width));
  double q=std::pow(rmax,p-1)+(beta==0?0:beta*std::pow(rmax,n-1));
  double map=g*((p-1)*std::pow(rmax,p-2)+(beta==0?0:beta*(n-1)*std::pow(rmax,n-2)));
  max_map=std::max(max_map,map);
  if(rmax+(lab?g*q:0)<1.-2e-13)return 0;
  double mid=.5*(lo+hi),v=value(mid,lab);
  double L=lab?(1+map)*speed+q:speed;
  if(v+L*h*(hi-lo)*.5 < -2e-13)return 0;
  // A bound on (|R|^2)'' certifies monotonicity on sufficiently short
  // intervals. This also prunes intervals immediately preceding a crossing,
  // without mistaking Lipschitz overestimation for unresolved grazing.
  B work=b;std::array<std::array<double,2>,7> db{};
  for(int i=0;i<7;++i)for(int j=0;j<2;++j)db[i][j]=7*(b[i+1][j]-b[i][j])/width;
  for(int k=7;k>0;--k)for(int i=0;i<k;++i)for(int j=0;j<2;++j)work[i][j]=.5*(work[i][j]+work[i+1][j]);
  for(int k=6;k>0;--k)for(int i=0;i<k;++i)for(int j=0;j<2;++j)db[i][j]=.5*(db[i][j]+db[i+1][j]);
  double rx=work[0][0],ry=work[0][1],vx=db[0][0],vy=db[0][1];
  double second=2*(speed*speed+rmax*acc);
  if(lab){
   std::complex<double> z(rx,ry);double a=std::remainder((t+h*mid)/g+phase,PI2);
   auto cp=std::complex<double>(std::sin(a),std::cos(a));
   auto cn=beta*std::complex<double>(std::sin(a),-std::cos(a));
   auto d=cp*std::pow(z,p-1)+(beta==0?std::complex<double>{}:cn*std::pow(z,n-1));
   auto H=double(p-1)*cp*std::pow(z,p-2)+(beta==0?std::complex<double>{}:double(n-1)*cn*std::pow(z,n-2));
   auto dt=std::complex<double>(std::cos(a),-std::sin(a))*std::pow(z,p-1)+(beta==0?std::complex<double>{}:beta*std::complex<double>(std::cos(a),std::sin(a))*std::pow(z,n-1));
   double hvx=H.real()*vx-H.imag()*vy,hvy=-H.imag()*vx-H.real()*vy;
   rx+=g*d.real();ry-=g*d.imag();vx+=g*hvx+dt.real();vy+=g*hvy-dt.imag();
   double Hbound=map/g;
   double third=(p<=2?0:(p-1)*(p-2)*std::pow(rmax,p-3))+(beta==0||n<=2?0:beta*(n-1)*(n-2)*std::pow(rmax,n-3));
   double A=(1+map)*acc+g*third*speed*speed+2*Hbound*speed+q/g;
   second=2*(L*L+(rmax+g*q)*A);
  }
  double derivative=2*(rx*vx+ry*vy);
  if(derivative-second*width*.5>1e-14){
   double vl=value(lo,lab),vr=value(hi,lab);
   if(vr<=0)return 0;
   if(vl<=0){left=lo;right=hi;return 1;}
  }
  if(derivative+second*width*.5 < -1e-14 && value(lo,lab)<=0)return 0;
  if(depth>=48 || h*(hi-lo)/g/PI2<1e-10){
   double vl=value(lo,lab),vr=value(hi,lab);
   if(vl<=0 && vr>0){left=lo;right=hi;return 1;}
   if(vl<=0 && v>0){left=lo;right=mid;return 1;}
   if(vl>0){left=right=lo;return 1;}
   return -1;
  }
  B a,c;split(b,a,c);
  int found=search(a,lo,mid,depth+1,lab,left,right);
  return found==0?search(c,mid,hi,depth+1,lab,left,right):found;
 }
 double root(double lo,double hi,bool lab){
  for(int k=0;k<60&&hi-lo>2e-15;++k){double mid=.5*(lo+hi);if(value(mid,lab)>0)hi=mid;else lo=mid;}
  return .5*(lo+hi);
 }
};
static double energy(const V& y,int p,int n,double beta){
 double r2=y[0]*y[0]+y[1]*y[1];return y[2]*y[2]+y[3]*y[3]+std::pow(r2,p-1)+(beta==0?0:beta*beta*std::pow(r2,n-1));
}
extern "C" __declspec(dllexport) void average_rhs(int p,int n,double beta,const double* y,double* output){
 Force f{p,n,beta};V s;std::copy(y,y+4,s.begin());V v=f(0,s);std::copy(v.begin(),v.end(),output);
}
extern "C" __declspec(dllexport) double reconstructed_radius(int p,int n,double beta,double g,double phase,const double* y,double tau){
 V s;std::copy(y,y+4,s.begin());V F[7]{};Event e{p,n,beta,g,phase,g*tau,0,s,F};return e.value(0,true)+1;
}
extern "C" __declspec(dllexport) int average_integrate(int p,int n,double beta,double g,double phase,const double* initial,
 double horizon_rf,double rtol,double atol,double max_slow_step,Result* out){
 *out={};out->centre_exit_rf=out->m3_exit_rf=-1;
 V y;std::copy(initial,initial+4,y.begin());Force force{p,n,beta};
 double t=0,duration=g*PI2*horizon_rf,next_h=std::min(.001,max_slow_step);
 double E0=energy(y,p,n,beta),j0=y[0]*y[3]-y[1]*y[2];
 auto finish=[&](){out->reached_rf=t/g/PI2;out->nfev=force.calls;std::copy(y.begin(),y.end(),out->final_state);return 0;};
 if(norm(y[0],y[1])>=1){out->centre_status=3;out->centre_exit_rf=0;}
 V empty[7]{};Event initial_event{p,n,beta,g,phase,0,0,y,empty};
 if(initial_event.value(0,true)>=0){out->m3_status=3;out->m3_exit_rf=0;}
 V f=force(0,y),trial;
 while(t<duration){
  double min_h=10*(std::nextafter(t,std::numeric_limits<double>::infinity())-t);
  double h=std::min({next_h,max_slow_step,duration-t});bool rejected=false;V K[16],yn,fn;
  double error;
  for(;;){
   if(h<min_h || ++out->steps>2000000){if(!out->centre_status)out->centre_status=2;if(!out->m3_status)out->m3_status=2;return finish();}
   K[0]=f;
   for(int s=1;s<12;++s){for(int j=0;j<4;++j){double sum=0;for(int k=0;k<s;++k)sum+=AA[s][k]*K[k][j];trial[j]=y[j]+h*sum;}K[s]=force(t+CC[s]*h,trial);}
   for(int j=0;j<4;++j){double sum=0;for(int k=0;k<12;++k)sum+=BB[k]*K[k][j];yn[j]=y[j]+h*sum;}
   fn=force(t+h,yn);K[12]=fn;double e5=0,e3=0;
   for(int j=0;j<4;++j){double a=0,b=0;for(int k=0;k<13;++k){a+=EE5[k]*K[k][j];b+=EE3[k]*K[k][j];}double sc=atol+rtol*std::max(std::abs(y[j]),std::abs(yn[j]));e5+=(a/sc)*(a/sc);e3+=(b/sc)*(b/sc);}
   error=(e5==0&&e3==0)?0:std::abs(h)*e5/std::sqrt((e5+.01*e3)*4);
   if(!std::isfinite(error)){if(!out->centre_status)out->centre_status=2;if(!out->m3_status)out->m3_status=2;return finish();}
   if(error<1)break;h*=std::max(.2,.9*std::pow(error,-.125));rejected=true;
  }
  next_h=h*(error==0?10:std::min(10.,.9*std::pow(error,-.125)));if(rejected)next_h=std::min(next_h,h);
  for(int s=13;s<16;++s){for(int j=0;j<4;++j){double sum=0;for(int k=0;k<s;++k)sum+=AA[s][k]*K[k][j];trial[j]=y[j]+h*sum;}K[s]=force(t+CC[s]*h,trial);}
  V F[7];for(int j=0;j<4;++j){double d=yn[j]-y[j];F[0][j]=d;F[1][j]=h*f[j]-d;F[2][j]=2*d-h*(fn[j]+f[j]);for(int i=0;i<4;++i){double sum=0;for(int k=0;k<16;++k)sum+=DD[i][k]*K[k][j];F[i+3][j]=h*sum;}}
  B b=bernstein(y,F);Event ev{p,n,beta,g,phase,t,h,y,F};
  for(bool lab:{false,true}){
   int& status=lab?out->m3_status:out->centre_status;if(status)continue;
   double lo=0,hi=1;int found=ev.search(b,0,1,0,lab,lo,hi);
   if(found<0)status=2;
   if(found>0){status=1;double rf=(t+h*ev.root(lo,hi,lab))/g/PI2;if(lab)out->m3_exit_rf=rf;else out->centre_exit_rf=rf;}
  }
  out->event_nodes+=ev.nodes;out->max_map_bound=std::max(out->max_map_bound,ev.max_map);
  t+=h;y=yn;f=fn;
  out->max_energy_error=std::max(out->max_energy_error,std::abs(energy(y,p,n,beta)-E0));
  out->max_j_error=std::max(out->max_j_error,std::abs(y[0]*y[3]-y[1]*y[2]-j0));
  if(out->centre_status && out->m3_status)return finish();
 }
 return finish();
}
