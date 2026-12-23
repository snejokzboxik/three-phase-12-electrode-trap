from three_phase_trap.retention_v20 import *
from time import perf_counter
import sys

if __name__=='__main__':
    if sys.argv[1]=='pilot':
        for m in (50000,100000,200000):
            for n in C['pilot']:
                t=perf_counter()
                a=scan('R44',m,n)
                print(m,n,[survived(a,h).mean() for h in C['periods']],perf_counter()-t,flush=True)
            fine=scan('R44',m,n,steps=128)
            print('refined',survived(fine,5000).mean(),np.sum(survived(fine,5000)!=survived(a,5000)),flush=True)
