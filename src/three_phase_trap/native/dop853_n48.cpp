// Full harmonic RF force and DOP853 (8/5/3), double precision, no fast-math.
// Numerical tableau exported from the installed SciPy (BSD-3-Clause).
// Whole-step radius check uses degree-14 Bernstein coefficients of |r|^2-R^2.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include "dop853_table.h"
using V = std::array<double,4>;
constexpr double PI2=6.283185307179586476925286766559;
struct Result { int status, hidden_exit; long long steps,nfev; double reached_rf,escape_rf,max_radius; double state[4]; };
struct Force {
 const double *coeff; int n; double coupling,phase,radius,offset; long long calls=0;
 V operator()(double time,const V &y) {
  ++calls; double x=y[0],yy=y[1],r=std::sqrt(x*x+yy*yy);
  if(r>radius){x*=radius/r; yy*=radius/r;}
  std::complex<double> z(x,yy),dc(0,0),ds(0,0);
  for(int k=n-1;k>=1;--k){dc=dc*z+double(k)*std::complex<double>(coeff[4*k],coeff[4*k+1]);ds=ds*z+double(k)*std::complex<double>(coeff[4*k+2],coeff[4*k+3]);}
  double a=std::remainder(offset+time+phase,PI2),co=std::cos(a),si=std::sin(a);
  auto d=co*dc+si*ds;
  return {y[2],y[3],-coupling*d.real(),coupling*d.imag()};
 }
};
static double norm4(const V &a){double q=0;for(double v:a)q+=v*v;return std::sqrt(q/4.);}
static V dense_value(const V &old,const V F[7],double x){V y{};for(int i=0;i<7;++i)for(int j=0;j<4;++j)y[j]=(y[j]+F[6-i][j])*(i%2==0?x:1-x);for(int j=0;j<4;++j)y[j]+=old[j];return y;}
static double choose(int n,int k){double v=1;for(int i=1;i<=k;++i)v*=double(n-i+1)/i;return v;}
static void radial_curve(const V &old,const V F[7],double radius,double out[15]){
 double b[8][2]{},next[8][2]{};
 for(int it=0;it<7;++it){int n=it;
  for(int k=0;k<=n;++k)for(int j=0;j<2;++j)b[k][j]+=F[6-it][j];
  for(auto &row:next)for(double &v:row)v=0;
  for(int k=0;k<=n;++k)for(int j=0;j<2;++j){
   if(it%2==0)next[k+1][j]=b[k][j]*double(k+1)/(n+1);
   else next[k][j]=b[k][j]*(1.-double(k)/(n+1));
  }
  for(int k=0;k<8;++k)for(int j=0;j<2;++j)b[k][j]=next[k][j];
 }
 for(auto &row:b){row[0]+=old[0];row[1]+=old[1];}
 static const auto weights=[](){std::array<std::array<double,8>,15> w{};
  for(int k=0;k<=14;++k)for(int i=std::max(0,k-7);i<=std::min(7,k);++i)w[k][i]=choose(7,i)*choose(7,k-i)/choose(14,k);return w;}();
 for(int k=0;k<=14;++k){double sum=0;for(int i=std::max(0,k-7);i<=std::min(7,k);++i)
   sum+=(b[i][0]*b[k-i][0]+b[i][1]*b[k-i][1])*weights[k][i];
  out[k]=sum-radius*radius;
 }
}
// Earliest outward bracket, with conservative subdivision. Unresolved grazing
// is an explicit error; no displacement or velocity is ever nudged.
static int bracket(const double b[15],double lo,double hi,int depth,int &nodes,double &left,double &right){
 if(++nodes>4096)return -1;
 constexpr double tol=1024*std::numeric_limits<double>::epsilon();
 double maximum=*std::max_element(b,b+15);if(maximum<=tol)return 0;
 if(b[0]>tol){left=right=lo;return 1;}
 bool rising=true;for(int i=0;i<14;++i)if(b[i+1]<b[i])rising=false;
 if(rising && b[0]<=0 && b[14]>0){left=lo;right=hi;return 1;}
 if(depth>=48)return -1;
 double work[15],a[15],c[15];std::copy(b,b+15,work);a[0]=work[0];c[14]=work[14];
 for(int n=14;n>0;--n){for(int i=0;i<n;++i)work[i]=.5*(work[i]+work[i+1]);a[15-n]=work[0];c[n-1]=work[n-1];}
 double mid=.5*(lo+hi);int found=bracket(a,lo,mid,depth+1,nodes,left,right);
 return found==0?bracket(c,mid,hi,depth+1,nodes,left,right):found;
}
extern "C" __declspec(dllexport) void rf_rhs(const double *coeff,int n,double coupling,double phase,double radius,double time,const double *state,double *output){
 Force f{coeff,n,coupling,phase,radius,0};V y;std::copy(state,state+4,y.begin());V v=f(time,y);std::copy(v.begin(),v.end(),output);
}
extern "C" __declspec(dllexport) int rf_integrate(const double *coeff,int n,double coupling,double phase,double radius,const double *initial,
 double first_rf,double last_rf,double rtol,double atol,double step_rf,int samples_per_rf,Result *out){
 *out={};out->status=2;out->escape_rf=-1;
 V y;std::copy(initial,initial+4,y.begin());double maximum=std::hypot(y[0],y[1]);
 auto finish=[&](int status,double t,const V &state,Force &force){out->status=status;out->reached_rf=first_rf+t/PI2;out->escape_rf=status==1?out->reached_rf:-1;
  out->max_radius=maximum;out->nfev=force.calls;std::copy(state.begin(),state.end(),out->state);return status;};
 Force force{coeff,n,coupling,phase,radius,PI2*first_rf};
 if(maximum>=radius)return finish(1,0,y,force);
 double duration=(last_rf-first_rf)*PI2,max_step=step_rf*PI2,t=0;
 V f=force(0,y),scale,z0,z1;
 for(int j=0;j<4;++j){scale[j]=atol+std::abs(y[j])*rtol;z0[j]=y[j]/scale[j];z1[j]=f[j]/scale[j];}
 double d0=norm4(z0),d1=norm4(z1),h0=std::min(duration,(d0<1e-5||d1<1e-5)?1e-6:.01*d0/d1);
 V trial;for(int j=0;j<4;++j)trial[j]=y[j]+h0*f[j];V f1=force(h0,trial),z2;
 for(int j=0;j<4;++j)z2[j]=(f1[j]-f[j])/scale[j];double d2=norm4(z2)/h0;
 double h1=(d1<=1e-15&&d2<=1e-15)?std::max(1e-6,h0*.001):std::pow(.01/std::max(d1,d2),.125);
 double next_h=std::min({100*h0,h1,duration,max_step});
 long long sample_count=std::max(2LL,(long long)std::ceil((last_rf-first_rf)*samples_per_rf)+1),tick=1;
 double sample_step=duration/(sample_count-1);
 while(t<duration){
  double min_h=10*(std::nextafter(t,std::numeric_limits<double>::infinity())-t),h=std::clamp(next_h,min_h,max_step);bool rejected=false;
  V K[16],yn,fn;double error=0;
  for(;;){if(h<min_h||++out->steps>20000000)return finish(2,t,y,force);h=std::min(duration,t+h)-t;
   K[0]=f;
   for(int s=1;s<12;++s){for(int j=0;j<4;++j){double sum=0;for(int k=0;k<s;++k)sum+=AA[s][k]*K[k][j];trial[j]=y[j]+h*sum;}K[s]=force(t+CC[s]*h,trial);}
   for(int j=0;j<4;++j){double sum=0;for(int k=0;k<12;++k)sum+=BB[k]*K[k][j];yn[j]=y[j]+h*sum;}
   fn=force(t+h,yn);K[12]=fn;double e5=0,e3=0;
   for(int j=0;j<4;++j){double a=0,b=0;for(int k=0;k<13;++k){a+=EE5[k]*K[k][j];b+=EE3[k]*K[k][j];}
    double sc=atol+rtol*std::max(std::abs(y[j]),std::abs(yn[j]));e5+=(a/sc)*(a/sc);e3+=(b/sc)*(b/sc);}
   error=(e5==0&&e3==0)?0:std::abs(h)*e5/std::sqrt((e5+.01*e3)*4);
   if(!std::isfinite(error))return finish(2,t,y,force);
   if(error<1)break;h*=std::max(.2,.9*std::pow(error,-.125));rejected=true;
  }
  next_h=h*(error==0?10:std::min(10.,.9*std::pow(error,-.125)));if(rejected)next_h=std::min(next_h,h);
  for(int s=13;s<16;++s){for(int j=0;j<4;++j){double sum=0;for(int k=0;k<s;++k)sum+=AA[s][k]*K[k][j];trial[j]=y[j]+h*sum;}K[s]=force(t+CC[s]*h,trial);}
  V F[7];for(int j=0;j<4;++j){double delta=yn[j]-y[j];F[0][j]=delta;F[1][j]=h*K[0][j]-delta;F[2][j]=2*delta-h*(fn[j]+K[0][j]);
   for(int i=0;i<4;++i){double sum=0;for(int k=0;k<16;++k)sum+=DD[i][k]*K[k][j];F[i+3][j]=h*sum;}}
  double curve[15],lo=0,hi=1;radial_curve(y,F,radius,curve);int nodes=0;
  int found=bracket(curve,0,1,0,nodes,lo,hi);if(found<0)return finish(2,t,y,force);
  double accepted=1;
  if(found){if(std::hypot(yn[0],yn[1])<radius)out->hidden_exit=1;
   if(lo!=hi)for(int k=0;k<60&&hi-lo>2e-15;++k){double mid=.5*(lo+hi);V p=dense_value(y,F,mid);if(p[0]*p[0]+p[1]*p[1]>radius*radius)hi=mid;else lo=mid;}
   accepted=.5*(lo+hi);
  }
  while(tick<sample_count){double clock=tick==sample_count-1?duration:tick*sample_step;if(clock>t+h*accepted)break;
   V p=dense_value(y,F,(clock-t)/h);maximum=std::max(maximum,std::hypot(p[0],p[1]));++tick;}
  if(found){V state=dense_value(y,F,accepted);maximum=std::max(maximum,std::hypot(state[0],state[1]));return finish(1,t+h*accepted,state,force);}
  t+=h;y=yn;f=fn;
 }
 return finish(0,duration,y,force);
}
