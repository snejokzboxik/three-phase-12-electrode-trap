"""Regression: constructor defaults cannot be changed by rebinding module RHO."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_v11_fem_checks as runner

@pytest.mark.parametrize('kind', ['A','B','C'])
def test_explicit_sector_rotation_and_consistent_standing_projection(monkeypatch,kind):
    called={}
    monkeypatch.setattr(runner.SectorSolution,'load',lambda path:SimpleNamespace(degree=4))
    monkeypatch.setattr(runner,'load_gmsh_mesh',lambda path:object())
    def field(sector,geometry,*,amplitude,rotation_factor):
        called['rotation']=rotation_factor
        return SimpleNamespace(gx=np.array([1+2j]),gy=np.array([3+4j]),potential_coefficients=np.array([5+6j]))
    monkeypatch.setattr(runner,'DirectFEMRF',field)
    monkeypatch.setattr(runner,'NativeTrajectory',lambda f,r:SimpleNamespace(field=f))
    before=runner.direct_fem.RHO
    runner.init_worker(50,kind)
    assert called['rotation']==(-1+0j if kind=='C' else before)
    assert runner.direct_fem.RHO==before
    f=runner._runner.field
    assert all(np.all(getattr(f,k).imag==0) for k in ('gx','gy','potential_coefficients'))==(kind=='B')
