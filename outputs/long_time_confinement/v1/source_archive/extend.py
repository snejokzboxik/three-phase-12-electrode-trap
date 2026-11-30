from run import *
import pathlib,time
@njit(cache=True,parallel=True)
def extend(arr,steps,begin,end,volts):
 out=arr.copy();h=2*np.pi/steps;w1=1/(2-2**(1/3));w0=1-2*w1
 phases=np.empty((steps,3,2))
 for i in range(steps):
  for j,off in enumerate((w1/2,w1+w0/2,w1+w0+w1/2)):
   t=h*(i+off);phases[i,j,0]=np.sin(t);phases[i,j,1]=np.cos(t)
 for j in prange(len(arr)):
  if arr[j,4]!=0: continue
  model=int(arr[j,0]);z=arr[j,5]+1j*arr[j,6];v=arr[j,7]+1j*arr[j,8];k=E*volts[model]/(m*R*R*omega**2);peak=arr[j,3];status=0;exit=-1.
  for t in range(begin,end):
   for i in range(steps):
    z+=h*w1/2*v;v+=h*w1*k*force(z,model,phases[i,0,0],phases[i,0,1]);z+=h*(w1+w0)/2*v
    v+=h*w0*k*force(z,model,phases[i,1,0],phases[i,1,1]);z+=h*(w0+w1)/2*v
    v+=h*w1*k*force(z,model,phases[i,2,0],phases[i,2,1]);z+=h*w1/2*v
    rad=abs(z);peak=max(peak,rad)
    if not np.isfinite(rad):exit=t+(i+1)/steps;status=2;break
    if rad>=1:exit=t+(i+1)/steps;status=1;break
   if status:break
  out[j,2]=exit;out[j,3]=peak;out[j,4]=status;out[j,5]=z.real;out[j,6]=z.imag;out[j,7]=v.real;out[j,8]=v.imag
 return out
if __name__=='__main__':
 norm=sys.argv[1];steps=int(sys.argv[2]);begin=int(sys.argv[3]);ends=list(map(int,sys.argv[4:]));volts=np.array([250.,353.5533906,755.6575063]) if norm=='matched' else np.full(3,250.)
 prefix=f'{norm}_{steps}_';suffix='_p8.csv';d=pd.read_csv(prefix+str(begin)+suffix);cols=list(d.columns);d.scheme=d.scheme.map(dict(zip('RSD',range(3))));arr=d[cols[:9]].to_numpy(dtype=float);t=time.monotonic()
 for end in ends:
  arr=extend(arr,steps,begin,end,volts);d=pd.DataFrame(arr,columns=cols[:9]);d.scheme=d.scheme.astype(int).map(dict(enumerate('RSD')));d.id=d.id.astype(int);d['replicate']=d.id//256;name=prefix+str(end)+suffix;d.to_csv(name+'.tmp',index=False);pathlib.Path(name+'.tmp').replace(name);print(end,d[d.status==0].groupby('scheme').size().to_dict(),f'elapsed {time.monotonic()-t:.2f}',flush=True);begin=end
