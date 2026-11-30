"""Native P4 check of the first archive-late R/S IDs (selected before new runs).

These controls end at 1000 RF. They audit disagreements near the beginning
of the imported tail and do not certify native-P4 propagation to 100000 RF.
"""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
import run_v11_fem_checks as native
import run_acceptance_v12 as old
import numpy as np
from run_long_time_confinement import BASE,models

if __name__=='__main__':
    ms=models();starts=np.loadtxt(BASE/'source_archive/starts_p8.csv',delimiter=',',skiprows=1)
    scales=np.array([old.LENGTH,old.LENGTH,old.LENGTH*old.OMEGA,old.LENGTH*old.OMEGA]);cases=[]
    for s,k,i in [('R','A',2027),('S','B',318)]:
        cases.append(dict(model=k,**dict(zip(native.STATE,starts[i]*scales)),phase_rad=0.,voltage_V=ms[s][1]['voltage_V'],reason=f'archive-first-late-{s}-id{i}'))
    native.run_checks(BASE/'native_P4_archive_disagreements',cases,2,horizon=1000,segment=25)
