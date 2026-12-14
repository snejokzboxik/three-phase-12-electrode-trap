import numpy as np,pandas as pd
from scipy.integrate import solve_ivp
from certificate import ROOT,jobs,poly,primitive,constants

def functions(f,h):
    def d(z,t,j=0): return poly(f,z,j)*np.exp(-1j*t)+poly(h,z,j)*np.exp(1j*t)
    def dt(z,t,j=0): return 1j*(-poly(f,z,j)*np.exp(-1j*t)+poly(h,z,j)*np.exp(1j*t))
    def a(z): return -(np.conj(poly(f,z,1))*poly(f,z)+np.conj(poly(h,z,1))*poly(h,z))
    def lab(t,Y): z,v=Y; return np.array([v,-np.conj(d(z,t))])
    def slow(t,Y): z,v=Y; return np.array([v,a(z)])
    def center(t,Y):
        z,v=Y; xi=np.conj(d(z,t)); q=d(z,t,1); rhs=-np.conj(d(z+xi,t)-d(z,t)+2*dt(z,t,1)*v+d(z,t,2)*v*v)
        acc=(rhs-np.conj(q*rhs))/(1-abs(q)**2)
        return np.array([v,acc])
    def transform(t,Y): z,v=Y; return np.array([z+np.conj(d(z,t)),v+np.conj(d(z,t,1)*v+dt(z,t))])
    return d,dt,a,lab,slow,center,transform

def main():
    rows=[]; rng=np.random.default_rng(1701); rng2=np.random.default_rng(1702); checks=[]
    for i,g,e,phase,f,h in jobs(ROOT/'data/jobs_long.txt'):
        for scale in [1,.25,.0625]:
            ff,hh=f*scale,h*scale; d,dt,a,lab,slow,center,transform=functions(ff,hh)
            # fixed cold interior starts, distinct from long survival sample
            for k in range(3):
                z0=.3*np.sqrt(rng.random())*np.exp(2j*np.pi*rng.random()); v0=.15*g*scale*np.exp(2j*np.pi*rng.random()); Y=np.array([z0,v0]); r=.65; vmax=max(.05*g*scale,.6*g*scale); c=constants(ff,hh,r,vmax)
                if c is None: continue
                def evt(t,Y): return min(r-abs(Y[0]),vmax-abs(Y[1]));
                evt.terminal=True; evt.direction=-1
                t0=phase; t1=t0+2*np.pi*3
                opts=dict(method='DOP853',rtol=2e-11,atol=2e-13,max_step=.15,dense_output=True)
                xc=solve_ivp(center,[t0,t1],Y,events=evt,**opts); xs=solve_ivp(slow,[t0,t1],Y,events=evt,**opts); end=min(xc.t[-1],xs.t[-1]); xl=solve_ivp(lab,[t0,end],transform(t0,Y),**opts)
                tt=np.linspace(t0,end,301); cc=xc.sol(tt); ss=xs.sol(tt); ll=xl.sol(tt); rec=np.array([transform(t,cc[:,j]) for j,t in enumerate(tt)]).T
                p0=abs(primitive(ff,hh,z0,v0,t0)); L=c['L']; root=np.sqrt(L); t=tt-t0
                b=(p0+c['P'])*np.sinh(root*t)/root+c['rem']*2*np.sinh(root*t/2)**2/L
                dz=abs(cc[0]-ss[0]); laberr=abs(rec[0]-ll[0]); poserr=abs(ll[0]-np.array([transform(t,ss[:,j])[0] for j,t in enumerate(tt)]))
                E=.5*(abs(cc[1])**2+abs(poly(ff,cc[0]))**2+abs(poly(hh,cc[0]))**2); p=primitive(ff,hh,cc[0],cc[1],tt); Et=E-np.real(np.conj(cc[1])*p)
                rows.append(dict(field=i,scale=scale,start=k,horizon_rf=(end-t0)/(2*np.pi),transform_max_err=np.max(laberr),center_max_err=np.max(dz),bound_end=b[-1],bound_violation=np.max(dz-b),lab_bound_violation=np.max(poserr-(1+c['m1'])*b),energy_bound_violation=np.max(abs(Et-Et[0])-c['C']*t),full3=int(end>=t1-1e-10)))
            # verify primitive identity at fixed z,V via finite difference and exact RHS decomposition
            for k in range(12):
                z=.6*np.sqrt(rng2.random())*np.exp(2j*np.pi*rng2.random()); v=.5*g*scale*np.exp(2j*np.pi*rng2.random()); t=rng2.uniform(0,2*np.pi); ep=np.exp(1j*t)
                cross=-(np.conj(poly(ff,z,1))*poly(hh,z)*ep**2+np.conj(poly(hh,z,1))*poly(ff,z)/ep**2); Q=cross-2*np.conj(dt(z,t,1)*v)
                dp=(primitive(ff,hh,z,v,t+1e-5)-primitive(ff,hh,z,v,t-1e-5))/(2e-5)
                ac=center(t,[z,v])[1]; const=constants(ff,hh,.65,max(abs(v),.6*g*scale)); R=ac-a(z)-Q
                checks.append(dict(field=i,scale=scale,primitive_err=abs(dp-Q),R_norm=abs(R),R_bound=const['R'],acc_norm=abs(ac),acc_bound=const['B']))
    pd.DataFrame(rows).to_csv(ROOT/'data/trajectory_validation.csv',index=False); pd.DataFrame(checks).to_csv(ROOT/'data/local_validation.csv',index=False)
if __name__=='__main__':main()
