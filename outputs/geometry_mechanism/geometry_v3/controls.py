import numpy as np,pandas as pd
from pathlib import Path
b=Path('../geometry_mechanism_v2');co=np.load(b/'coeff.npy');p35=np.array([.5413596632303439,.17836218060880388,-1.4281409171576498e-14,.0011781342702390507,.005580715081867765,-6.622567078062858e-14,-.0003950263205931082,.0001691027614263152,-9.642286968869485e-14,-.000038835039773527005,-8.768344234673028e-7]);c35=np.array([.5413596632303368,-.17836218060872722,-2.594772270311796e-14,.001178134270176795,-.005580715081992364,1.0004150285958247e-13,-.00039502632030351953,-.00016910276131149211,2.2173972727412838e-13,-.00003883503951832186,8.768340822997247e-7]);d35=np.zeros(11);d35[:4]=[.676021106931908,.00979400855084259,-.00017059734035088266,-.00004834763881617771];arr=[];rows=[]
def add(label,s,a):rows.append([len(rows),label,s]);arr.append(a)
for i in [32,33]:
 s='R' if i==32 else 'S';add('base_h50',s,np.r_[co[i],1.,0.]);add('base_h35',s,np.r_[co[i,0],p35,c35 if s=='R' else c35*0,1.,0.]);
for i in [0,1,26,27,58,59]:add('MFS_'+str(i),'R' if i%2==0 else 'S',np.r_[co[i],1.,0.])
d=np.zeros(11);d[:4]=[.6759840978648081,.00979482702576701,-.0001704191194963501,-.0000483310287756715];k=co[32,0]*755.657506298/250
for a,l in [(d,'base_h50'),(d35,'base_h35')]:add(l,'D',np.r_[k,a,a*0,1.,1.])
# selected map regimes; includes all three schemes at highest coupling/lowest energy and base energy.
scan=np.load('coeff.npy');des=pd.read_csv('design.csv');
for i in [0,1,2,57,58,59,237,238,239,300,301,302]:add('map_case_'+str(i),des.iloc[i].scheme,scan[i])
pd.DataFrame(rows,columns=['case','label','scheme']).to_csv('control_design.csv',index=False);np.save('control_coeff.npy',arr);np.array(arr).tofile('cases_control.bin')
