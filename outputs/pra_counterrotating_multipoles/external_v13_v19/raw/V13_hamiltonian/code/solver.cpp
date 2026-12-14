#include <array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include <complex>
#include <omp.h>
#include HEADER
using Z=std::complex<double>;
Vec operator+(Vec a,Vec b){for(int i=0;i<4;i++)a[i]+=b[i];return a;}
Vec operator-(Vec a,Vec b){for(int i=0;i<4;i++)a[i]-=b[i];return a;}
Vec operator*(double a,Vec b){for(double &v:b)v*=a;return b;}
Vec J(Vec a){return {a[2]/g,a[3]/g,-a[0]/g,-a[1]/g};}
Vec mult(double A[4][4],Vec x){Vec y{};for(int i=0;i<4;i++)for(int j=0;j<4;j++)y[i]+=A[i][j]*x[j];return y;}
double E[4][4];double eps2=1.;
Vec f(Vec x){return eps2*J(gradH(x));}
Vec rk(Vec x,double h){Vec e=mult(E,x),k1=f(x),k2=f(e+h/2*mult(E,k1)),k3=f(e+h/2*k2),k4=f(mult(E,e)+h*mult(E,k3));return mult(E,e)+(h/6)*(mult(E,mult(E,k1))+2*mult(E,k2)+2*mult(E,k3)+k4);}
Vec gen1(Vec x,double t,double eps){return (2*eps)*J(gradQ(x,cos(sigma*t),sin(sigma*t)));}
Vec gen2(Vec x,double t,double eps){return (2*eps*eps)*J(gradS2(x,cos(2*sigma*t),sin(2*sigma*t)));}
Vec map(Vec x,double t,int order,double eps){Vec s=gen1(x,t,eps);if(order==1)return x+s;return x+gen1(x+0.5*s,t,eps)+gen2(x,t,eps);}
double norm(Vec x){double a=0;for(auto v:x)a=std::max(a,std::abs(v));return a;}
bool finite(Vec x){for(auto v:x)if(!std::isfinite(v))return false;return true;}
double rad(Vec x){return hypot(x[0],x[1]);}
bool inv(Vec target,Vec& x,int order,double eps){x=target;for(int j=0;j<25;j++){Vec r=map(x,0,order,eps)-target;double er=norm(r);if(er<1e-10)return true;if(!finite(r)||norm(x)>20)return false;double m[4][5];for(int k=0;k<4;k++){Vec a=x,b=x;a[k]+=1e-6;b[k]-=1e-6;Vec d=(0.5e6)*(map(a,0,order,eps)-map(b,0,order,eps));for(int i=0;i<4;i++)m[i][k]=d[i];}for(int i=0;i<4;i++)m[i][4]=r[i];for(int k=0;k<4;k++){int p=k;for(int i=k+1;i<4;i++)if(std::abs(m[i][k])>std::abs(m[p][k]))p=i;for(int l=k;l<5;l++)std::swap(m[k][l],m[p][l]);if(std::abs(m[k][k])<1e-12)return false;double d=m[k][k];for(int l=k;l<5;l++)m[k][l]/=d;for(int i=0;i<4;i++)if(i!=k){d=m[i][k];for(int l=k;l<5;l++)m[i][l]-=d*m[k][l];}}Vec dx;for(int i=0;i<4;i++)dx[i]=m[i][4];bool ok=false;for(double a=1;a>=1./256;a*=.5){Vec z=x-a*dx;if(norm(map(z,0,order,eps)-target)<er){x=z;ok=true;break;}}if(!ok)return false;}return false;}
struct Result{int status;double time;double maxrad;double invres;};
int main(int argc,char**argv){int steps=atoi(argv[1]),periods=atoi(argv[2]),order=atoi(argv[3]),N=atoi(argv[4]),offset=atoi(argv[5]);double eps=atof(argv[6]);eps2=eps*eps;int n=atoi(argv[7]);Z a(atof(argv[8]),atof(argv[9])),b(atof(argv[10]),atof(argv[11]));double eta=atof(argv[12]);std::ifstream em(argv[13]);for(auto& row:E)for(double& x:row)em>>x;std::ifstream st(argv[14]);std::vector<Vec> starts;Vec x;while(st>>x[0]>>x[1]>>x[2]>>x[3])starts.push_back(x);std::vector<Result> r(N);double h=2*M_PI/steps;
#pragma omp parallel for schedule(dynamic,4) num_threads(4)
for(int j=0;j<N;j++){Vec s=starts[j+offset];Z z(s[0],s[1]),v=g*sqrt(eta)*Z(s[2],s[3]);Z d=a*z+eps*b*pow(z,n-1),dd=a+eps*double(n-1)*b*pow(z,n-2),dt=Z(0,1)*(eps*b*pow(z,n-1)-a*z);Z zz=z+conj(d),vv=v+conj(dd*v+dt);Vec y={zz.real(),zz.imag(),vv.real()/g,vv.imag()/g};if(abs(zz)>=1){r[j]={2,0,abs(zz),0};continue;}Vec x;if(!inv(y,x,order,eps)){r[j]={3,0,abs(zz),norm(map(x,0,order,eps)-y)};continue;}double er=norm(map(x,0,order,eps)-y);double maxr=abs(zz);int status=1;double t=periods;for(int i=0;i<periods*steps;i++){Vec nx=rk(x,h);if(!finite(nx)||norm(nx)>20){status=3;t=double(i)/steps;break;}double time=(i+1)*h;Vec lab=map(nx,time,order,eps);double rr=rad(lab);if(!finite(lab)){status=3;t=double(i)/steps;break;}maxr=std::max(maxr,rr);if(rr>=1){status=0;t=double(i+1)/steps;break;}x=nx;}r[j]={status,t,maxr,er};}
std::ofstream o(argv[15]);o.precision(17);o<<"id,status,exit_rf,max_sampled_r,inverse_residual\n";int ct[4]={};for(int j=0;j<N;j++){auto a=r[j];ct[a.status]++;o<<j+offset<<","<<a.status<<","<<a.time<<","<<a.maxrad<<","<<a.invres<<"\n";}printf("N=%d retained=%d lost=%d initial=%d unknown=%d\n",N,ct[1],ct[0],ct[2],ct[3]);}
