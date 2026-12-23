from three_phase_trap.retention_v21 import *
from time import perf_counter

if __name__=='__main__':
    print(verify_old(),flush=True)
    t = perf_counter()
    for j,(case,name,m,n) in enumerate(jobs()):
        a = get(case,name,m,n)
        print(j,case,name,m,n,round(perf_counter()-t,1),flush=True)
    for case,name,m in checks():
        get(case,name,m,P['fine_n'],P['fine_steps'])
        get(case,name,m,P['fine_n'],repeat=m==50000 and name in ['L50','R8'])
        print('checked',case,name,m,flush=True)
