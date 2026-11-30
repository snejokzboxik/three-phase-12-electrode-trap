import numpy as np, pandas as pd, sys
from scipy.stats import qmc
from numba import njit, prange, set_num_threads
set_num_threads(4)
# source: RF_R_quadratures_h50.json and RF_D_quadratures_h50.json at bbacf08
# symmetry-allowed modes; tiny numerical symmetry leakage omitted
rs=np.array([.5413395699434834,.17834938162715697,0,.001179327977600786,.005580520114895508,0,-.0003949022546076951,.0001691292350814999,0,-.000038827556171052964,-8.724684060872068e-7])
rc=np.array([.5413395699434994,-.17834938162710576,0,.0011793279772291942,-.005580520112995042,0,-.0003949022539326808,-.0001691292338805335,0,-.000038827552551479357,8.724625591962151e-7])
ds=np.array([.6759840978648081,.00979482702576701,-.0001704191194963501,-.0000483310287756715])
E=1.602176634e-19; m=100000*1.6605390666e-27; R=.008; omega=2*np.pi*1e5
@njit(cache=True,inline='always')
def force(z,model,s,c):
 z2=z*z; z3=z2*z; z4=z2*z2; acc=0j
 if model==2:
  z6=z3*z3; z12=z6*z6; w=z4*z
  for i in range(3,-1,-1):
   acc=acc*z12+(6+12*i)*ds[i]*s
  acc*=w
 else:
  w=z3
  for i in range(10,-1,-1):
   acc=acc*z4+4*(i+1)*(rs[i]*s+1j*(rc[i]*c if model==0 else 0.))
  acc*=z3
 return -acc.conjugate()
@njit(cache=True,parallel=True)
def integrate(starts,steps,end,volts):
 n=len(starts); out=np.zeros((3*n,9)); h=2*np.pi/steps; w1=1/(2-2**(1/3)); w0=1-2*w1
 phases=np.empty((steps,3,2))
 for i in range(steps):
  for j,off in enumerate((w1/2,w1+w0/2,w1+w0+w1/2)):
   t=h*(i+off); phases[i,j,0]=np.sin(t); phases[i,j,1]=np.cos(t)
 for j in prange(3*n):
  model=j//n; idx=j%n; a=starts[idx]; z=a[0]+1j*a[1]; v=a[2]+1j*a[3]; k=E*volts[model]/(m*R*R*omega**2); peak=abs(z); exit=-1.; status=0
  for t in range(end):
   for i in range(steps):
    z+=h*w1/2*v; v+=h*w1*k*force(z,model,phases[i,0,0],phases[i,0,1]); z+=h*(w1+w0)/2*v
    v+=h*w0*k*force(z,model,phases[i,1,0],phases[i,1,1]); z+=h*(w0+w1)/2*v
    v+=h*w1*k*force(z,model,phases[i,2,0],phases[i,2,1]); z+=h*w1/2*v
    rad=abs(z); peak=max(peak,rad)
    if not np.isfinite(rad): exit=t+(i+1)/steps; status=2; break
    if rad>=1: exit=t+(i+1)/steps; status=1; break
   if status: break
  out[j,0]=model;out[j,1]=idx;out[j,2]=exit;out[j,3]=peak;out[j,4]=status;out[j,5]=z.real;out[j,6]=z.imag;out[j,7]=v.real;out[j,8]=v.imag
 return out
if __name__=='__main__':
 steps,end,power=map(int,sys.argv[1:4]); normalization=sys.argv[4] if len(sys.argv)>4 else 'matched'; volts=np.array([250.,353.5533906,755.6575063]) if normalization=='matched' else np.full(3,250.)
 rows=[]; vmax=np.sqrt(2*5*E/m)/(R*omega)
 for k in range(8):
  u=qmc.Sobol(4,scramble=True,seed=121112+104729*k).random_base2(power); r=.0075/R*np.sqrt(u[:,0]); a=2*np.pi*u[:,1]; s=vmax*np.sqrt(u[:,2]); b=2*np.pi*u[:,3]; rows.extend(np.c_[r*np.cos(a),r*np.sin(a),s*np.cos(b),s*np.sin(b)])
 starts=np.array(rows); np.savetxt(f'starts_p{power}.csv',starts,delimiter=',',header='x_R,y_R,vx_Romega,vy_Romega',comments='')
 o=integrate(starts,steps,end,volts); d=pd.DataFrame(o,columns=['scheme','id','exit_rf','max_r_over_aperture','status','final_x_R','final_y_R','final_vx','final_vy']);d['scheme']=d.scheme.astype(int).map(dict(enumerate('RSD')));d['id']=d.id.astype(int);d['replicate']=d.id//(2**power); d.to_csv(f'{normalization}_{steps}_{end}_p{power}.csv',index=False)
 for t in [1000,3000,10000,30000,100000]:
  if t<=end: print(t,d.assign(ret=(d.exit_rf<0)|(d.exit_rf>t)).groupby('scheme').ret.sum().to_dict(),flush=True)
