"""Follow-up endpoint replication for the boundary normalizations."""
from tables_v21 import *

def normalization():
    rows=[]
    extra=[]
    for h,n in [(128,1024),(256,512)]:
        for case in ['base','rms','peak']:
            def pair(name):
                a,b = [get(case,name,m,n,h) for m in [50000,200000]]
                if name=='R8':
                    for m,x in [(50000,a),(200000,b)]:
                        extra.append(pd.DataFrame(dict(case=case,M=m,steps=h,id=np.arange(n),
                                                       exit_rf=x[:,0],peak=x[:,1],hidden=x[:,2])))
                return (a[:,0]<0).astype(int),(b[:,0]<0).astype(int)
            l,r = pair('R8')
            a,b = pair('R4')
            for start in ([0,512] if n==1024 else [0]):
                d = slice(start,n)
                rows.append([case,h,start,n-start,*ci((l-a)[d]),*ci((r-b)[d]),*ci((l-r)[d]),*ci((l-r-a+b)[d])])
    save('normalization',rows,'case steps first n d50 lo50 hi50 d200 lo200 hi200 C lo hi delta lo_delta hi_delta')
    pd.concat(extra).to_csv(D/'normalization_trials.csv',index=False)

if __name__=='__main__':
    normalization()
