import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from scipy.linalg import solve
import pandas as pd
from pathlib import Path
R=25/8; center=10/8
angles=np.arange(12)*np.pi/6; centers=center*np.exp(1j*angles)
# 2D disk Dirichlet Green function; fictitious sources strictly inside conductors.
def green(z,s):
 return np.log(np.abs((R*R-z[:,None]*s.conj())/(R*(z[:,None]-s))))
def fit(ae,n=48,nmax=96):
 a=ae/8; theta=2*np.pi*np.arange(n)/n
 b=(centers[:,None]+a*np.exp(1j*theta)).ravel(); s=(centers[:,None]+.60*a*np.exp(1j*theta)).ravel()
 rhs=np.repeat(np.cos(4*angles),n); rhs2=np.repeat(-np.sin(4*angles),n)
 w=solve(green(b,s),np.c_[rhs,rhs2],assume_a='gen')
 powers=np.arange(1,nmax+1); coeff=(s[None,:]**(-powers[:,None])-(s.conj()[None,:]/R**2)**powers[:,None])/powers[:,None]@w
 test=(centers[:,None]+a*np.exp(1j*(theta+np.pi/n))).ravel(); error=np.max(abs(green(test,s)@w-np.c_[rhs,rhs2]))
 t=2*np.pi*(np.arange(721)+.37)/721; z=np.exp(1j*t); exact=(-s.conj()[None,:]/(R**2-z[:,None]*s.conj())-1/(z[:,None]-s))@w
 deriv=np.polynomial.polynomial.polyval(z,(coeff[:48]*powers[:48,None]).T).T if False else np.stack([np.polynomial.polynomial.polyval(z,coeff[:48,j]*powers[:48]) for j in range(2)],axis=1)
 ferr=np.max(abs(deriv-exact))/np.max(abs(exact)); c=np.zeros((2,nmax+1),complex); c[:,1:]=coeff.T
 return c,error,ferr
if __name__=='__main__':
 radii=np.array([.6,.7,.8,.9,1.,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9]); fields=[]; rows=[]
 for a in radii:
  c,e,f=fit(a); cc,e2,f2=fit(a,64); dc=np.max(abs(c-cc)); fields.append(cc); rows.append([a,e,e2,f,f2,dc,cc[0,4].real,cc[0,8].real,abs(cc[0,8]/cc[0,4])]);print(rows[-1],flush=True)
 pd.DataFrame(rows,columns='rod_mm boundary_error48 boundary_error64 force_rel_N48_48src force_rel_N48_64src max_coeff_diff c4 c8 ratio'.split()).to_csv('field_validation.csv',index=False);np.save('fields.npy',np.array(fields)); np.save('radii.npy',radii)
