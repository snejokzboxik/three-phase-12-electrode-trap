import numpy as np, pandas as pd
fields=np.load('fields.npy'); radii=np.load('radii.npy'); starts=pd.read_csv('starts.csv').values[:1024]; starts.tofile('starts.bin')
rs=np.array([.5413395699434834,.17834938162715697,0,.001179327977600786,.005580520114895508,0,-.0003949022546076951,.0001691292350814999,0,-.000038827556171052964,-8.724684060872068e-7])
rc=np.array([.5413395699434994,-.17834938162710576,0,.0011793279772291942,-.005580520114895042,0,-.0003949022539326808,-.0001691292338805335,0,-.000038827552551479357,8.724625591962151e-7])
rows=[]; coeff=[]; scale=100000*1.6605390666e-27*.008**2*(2*np.pi*1e5)**2/1.602176634e-19
for label,p,c,ur,lam in [(f'g{a:.1f}',f[0,4:45:4].real,f[1,4:45:4].imag,250*rs[0]/f[0,4].real,1.) for a,f in zip(radii,fields)]+[(f'base_{mask}_k{lam:g}',rs*np.array([(mask=='full' or mask=='no8' and j!=1 or mask=='n4' and j==0 or mask=='n48' and j<2) for j in range(11)]),rc*np.array([(mask=='full' or mask=='no8' and j!=1 or mask=='n4' and j==0 or mask=='n48' and j<2) for j in range(11)]),250*lam,lam) for lam in [1.,.25,2.] for mask in ['n4','n48','full','no8']]:
 for scheme in ['R','S']:
  u=ur*(1 if scheme=='R' else np.sqrt(2)); k=u/scale; cc=c if scheme=='R' else c*0; rows.append([len(rows),label,scheme,u,k,lam]); coeff.append([k,*p,*cc])
for i in [0,9,13]:
 a=radii[i]; f=fields[i];p=f[0,4:45:4].real;c=f[1,4:45:4].imag
 for scheme in ['R','S']:
  u=250;k=u/scale;rows.append([len(rows),f'equal_g{a:.1f}',scheme,u,k,1]);coeff.append([k,*p,*(c if scheme=='R' else c*0)])
pd.DataFrame(rows,columns=['case','label','scheme','U','kappa','lambda']).to_csv('cases.csv',index=False);np.array(coeff).tofile('cases.bin');np.save('coeff.npy',np.array(coeff));print('scale',scale,'cases',len(rows))
