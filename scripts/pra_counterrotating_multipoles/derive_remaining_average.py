"""Generate G's arbitrary-quadrature kernel from frozen D's dense integrator.

No D source is changed. All substitutions are asserted, and the derived C++
file is a separate, inspectable, hashed release source.
"""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
source=ROOT/'src/three_phase_trap/native/synthetic_average.cpp'
target=ROOT/'src/three_phase_trap/native/remaining_average.cpp'
s=source.read_text(encoding='utf-8')
start=s.index('struct Force {');end=s.index('static V dense',start)
s=s[:start]+r'''
struct Poly {
 int n;double kappa,g;const double* a;
 // Packed columns: Re C, Im C, Re S, Im S, exactly as production RF.
 void derivatives(std::complex<double> z,std::complex<double>& dc,std::complex<double>& ds,
                  std::complex<double>& hc,std::complex<double>& hs)const{
  dc=ds=hc=hs=0.;
  for(int j=n-1;j>=1;--j){dc=dc*z+double(j)*std::complex<double>(a[4*j],a[4*j+1]);ds=ds*z+double(j)*std::complex<double>(a[4*j+2],a[4*j+3]);}
  for(int j=n-1;j>=2;--j){hc=hc*z+double(j*(j-1))*std::complex<double>(a[4*j],a[4*j+1]);hs=hs*z+double(j*(j-1))*std::complex<double>(a[4*j+2],a[4*j+3]);}
 }
 void bounds(double r,double& q,double& H,double& third)const{
  q=H=third=0.;
  for(int j=n-1;j>=1;--j)q=q*r+j*(std::hypot(a[4*j],a[4*j+1])+std::hypot(a[4*j+2],a[4*j+3]));
  for(int j=n-1;j>=2;--j)H=H*r+j*(j-1)*(std::hypot(a[4*j],a[4*j+1])+std::hypot(a[4*j+2],a[4*j+3]));
  for(int j=n-1;j>=3;--j)third=third*r+j*(j-1)*(j-2)*(std::hypot(a[4*j],a[4*j+1])+std::hypot(a[4*j+2],a[4*j+3]));
 }
 double energy(const V& y)const{
  std::complex<double> dc,ds,hc,hs;derivatives({y[0],y[1]},dc,ds,hc,hs);
  return y[2]*y[2]+y[3]*y[3]+.5*(kappa/g)*(kappa/g)*(std::norm(dc)+std::norm(ds));
 }
};
struct Force {
 const Poly& p;long long calls=0;
 V operator()(double,const V& y){
  ++calls;std::complex<double> dc,ds,hc,hs;p.derivatives({y[0],y[1]},dc,ds,hc,hs);
  auto a=-.5*(p.kappa/p.g)*(p.kappa/p.g)*(dc*std::conj(hc)+ds*std::conj(hs));
  return {y[2],y[3],a.real(),a.imag()};
 }
};
''' + s[end:]
s=s.replace('int p,n;double beta,g,phase,t,h;const V& old;const V* F;', 'const Poly& p;double g,phase,t,h;const V& old;const V* F;')
start=s.index('   std::complex<double> q(x,z);');end=s.index('  }return norm',start)
s=s[:start]+r'''   std::complex<double> dc,ds,hc,hs;p.derivatives({x,z},dc,ds,hc,hs);
   double angle=std::remainder((t+h*s)/g+phase,PI2);
   auto d=dc*std::cos(angle)+ds*std::sin(angle);
   x+=p.kappa*d.real();z-=p.kappa*d.imag();
''' + s[end:]
start=s.index('  double q=std::pow');end=s.index('  max_map=',start)
s=s[:start]+'''  double q,Hbound,third;p.bounds(rmax,q,Hbound,third);
  double map=p.kappa*Hbound;
'''+s[end:]
s=s.replace('rmax+(lab?g*q:0)','rmax+(lab?p.kappa*q:0)')
s=s.replace('(1+map)*speed+q:speed','(1+map)*speed+p.kappa/g*q:speed')
start=s.index('   std::complex<double> z(rx,ry);');end=s.index('   second=2*',start)
s=s[:start]+r'''   std::complex<double> dc,ds,hc,hs;p.derivatives({rx,ry},dc,ds,hc,hs);
   double a=std::remainder((t+h*mid)/g+phase,PI2);
   auto d=dc*std::cos(a)+ds*std::sin(a);
   auto H=hc*std::cos(a)+hs*std::sin(a);
   auto dt=-dc*std::sin(a)+ds*std::cos(a);
   double hvx=H.real()*vx-H.imag()*vy,hvy=-H.imag()*vx-H.real()*vy;
   rx+=p.kappa*d.real();ry-=p.kappa*d.imag();vx+=p.kappa*hvx+p.kappa/g*dt.real();vy+=p.kappa*hvy-p.kappa/g*dt.imag();
   double A=(1+map)*acc+p.kappa*third*speed*speed+2*p.kappa/g*Hbound*speed+p.kappa/(g*g)*q;
'''+s[end:]
s=s.replace('(rmax+g*q)*A','(rmax+p.kappa*q)*A')
start=s.index('static double energy(');end=s.index(' *out={};',start)
s=s[:start]+r'''
extern "C" __declspec(dllexport) void remaining_rhs(int n,const double* coeff,double kappa,double g,const double* y,double* output){
 Poly p{n,kappa,g,coeff};Force f{p};V s;std::copy(y,y+4,s.begin());V v=f(0,s);std::copy(v.begin(),v.end(),output);
}
extern "C" __declspec(dllexport) double remaining_radius(int n,const double* coeff,double kappa,double g,double phase,const double* y,double tau){
 Poly p{n,kappa,g,coeff};V s;std::copy(y,y+4,s.begin());V F[7]{};Event e{p,g,phase,g*tau,0,s,F};return e.value(0,true)+1;
}
extern "C" __declspec(dllexport) int remaining_integrate(int n,const double* coeff,double kappa,double g,double phase,const double* initial,
 double horizon_rf,double rtol,double atol,double max_slow_step,Result* out){
 Poly p{n,kappa,g,coeff};
'''+s[end:]
s=s.replace('Force force{p,n,beta}', 'Force force{p}')
s=s.replace('energy(y,p,n,beta)', 'p.energy(y)')
s=s.replace('Event initial_event{p,n,beta,g,phase,0,0,y,empty}', 'Event initial_event{p,g,phase,0,0,y,empty}')
s=s.replace('Event ev{p,n,beta,g,phase,t,h,y,F}', 'Event ev{p,g,phase,t,h,y,F}')
needle=' if(initial_event.value(0,true)>=0){out->m3_status=3;out->m3_exit_rf=0;}'
assert s.count(needle)==1
s=s.replace(needle,needle+'\n if(out->centre_status && !out->m3_status)out->m3_status=4;')
needle='  out->event_nodes+=ev.nodes;'
assert s.count(needle)==1
s=s.replace(needle,'''  // The native field audit covers |X|<=1 only. A reconstructed crossing
  // after centre domain loss is UNKNOWN, not a physical escape or retention.
  if(out->centre_status==1 && (out->m3_status==0 ||
       (out->m3_status==1 && out->m3_exit_rf>out->centre_exit_rf+1e-10))){out->m3_status=4;out->m3_exit_rf=-1;}
'''+needle)
assert 'beta' not in s and 'int p,n' not in s and 'energy(y,' not in s
s=s.replace('// Stage D central averaged dynamics, slow time sigma=g*tau, state (X,u).',
'''// Stage G arbitrary full-complex polynomial averaged dynamics.
// Derived reproducibly by derive_remaining_average.py from frozen stage D.
// Slow sigma=g_ref*tau; formal forward map; strict centre domain radius=1.
// max_j_error is angular momentum CHANGE, not error: noncentral fields allowed.''')
if target.exists():
    assert target.read_text(encoding='utf-8')==s,'Derived source differs'
else:target.write_text(s,encoding='utf-8')
print(target)
