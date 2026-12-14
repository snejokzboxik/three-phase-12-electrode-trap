from pathlib import Path
r=Path(__file__).parent
s=(r/'reference_scan.cpp').read_text(); p=s.index('void run('); q=s.index('int main(',p)
body=r'''struct Mat{double a[4][4];};struct Stage{Mat m[4];Phase p[3];};
inline void drift(C& z,C& u,const Mat& m){V a[4]={z.x,z.y,u.x,u.y},b[4];for(int i=0;i<4;i++){b[i]=a[0]*m.a[i][0]+a[1]*m.a[i][1]+a[2]*m.a[i][2]+a[3]*m.a[i][3];}z={b[0],b[1]};u={b[2],b[3]};}
inline C vel(C z,C u,double omega){return {u.x+omega*z.y,u.y-omega*z.x};}
std::string mats;
void run(Job J,int steps,int periods,const std::string& path){double h=2*M_PI/steps;std::ifstream in(mats+"/"+std::to_string(J.id)+".txt");int p;double omega;in>>p>>omega;std::vector<Stage> stages(p*steps);for(auto& t:stages){for(auto& m:t.m)for(auto& row:m.a)for(auto& x:row)in>>x;for(auto& ph:t.p)for(auto a:J.t)if(a.k!=2){double x,y;in>>x>>y;ph.push_back({x,y,a.k-1});}}if(!in){fprintf(stderr,"matrix read fail %d\n",J.id);abort();}
 std::vector<Result> r(starts.size());Z ep=std::polar(1.,J.phase);for(size_t k=0;k<starts.size();k+=8){C z{},u{};unsigned live=255;for(int a=0;a<8;a++){auto t=starts[k+a];Z zz(t.x,t.y),vv=J.g*sqrt(J.e)*Z(t.u,t.v),d=0,dd=0,dt=0;for(auto q:J.t){auto f=q.f*conj(ep),g=q.g*ep;d+=(f+g)*pow(zz,q.k-1);dd+=double(q.k-1)*(f+g)*pow(zz,q.k-2);dt+=Z(0,1)*(g-f)*pow(zz,q.k-1);}Z lab=zz+conj(d),v=vv+conj(dd*vv+dt);r[k+a]={1,double(periods)};if(abs(lab)>=1){r[k+a]={2,0};live&=~(1u<<a);lab=v=0;}z.x[a]=lab.real();z.y[a]=lab.imag();u.x[a]=v.real();u.y[a]=v.imag();}
 for(int it=0;it<periods*steps&&live;it++){C oz=z,ou=vel(z,u,omega);auto& t=stages[it%stages.size()];for(int j=0;j<3;j++){drift(z,u,t.m[j]);if(!t.p[j].empty())u=u+force(z,t.p[j])*(h*(j==1?w0:w));}drift(z,u,t.m[3]);C uv=vel(z,u,omega);C b=oz+ou*(h/3),c=z+uv*(-h/3);V b2=b.x*b.x+b.y*b.y,c2=c.x*c.x+c.y*c.y,z2=z.x*z.x+z.y*z.y;unsigned cand=live&mask_out(b2,c2,z2);if(cand){for(int a=0;a<8;a++)if(cand&(1<<a)){double t;if(!std::isfinite(z2[a])||!std::isfinite(c2[a])){r[k+a]={3,double(it)/steps};live&=~(1u<<a);}else if(hit(oz.x[a],oz.y[a],b.x[a],b.y[a],c.x[a],c.y[a],z.x[a],z.y[a],18,0,1,t)){r[k+a]={0,(it+t)/steps};live&=~(1u<<a);}}for(int a=0;a<8;a++)if(!(live&(1<<a)))z.x[a]=z.y[a]=u.x[a]=u.y[a]=0;}}
 }
 std::ofstream out(path+"/"+std::to_string(J.id)+".csv");out<<"id,status,exit_rf\n";int kept=0,err=0;for(size_t k=0;k<r.size();k++){out<<k<<","<<r[k].status<<","<<r[k].time<<"\n";kept+=r[k].status==1;err+=r[k].status==3;}printf("%d %d %d\n",J.id,kept,err);fflush(stdout);
}
'''
(r/'unified.cpp').write_text(s[:p]+body+s[q:].replace('int steps=atoi(argv[1])','mats=argv[6];int steps=atoi(argv[1])'))
