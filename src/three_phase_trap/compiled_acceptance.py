"""ctypes wrapper for separately built, checked full-N48 DOP853 backend."""
import ctypes as ct
from pathlib import Path
import numpy as np
from .dimensionless_dynamics_v12 import SegmentResult
ROOT=Path(__file__).resolve().parents[2]


class Result(ct.Structure):
    _fields_=[("status",ct.c_int),("hidden_exit",ct.c_int),("steps",ct.c_longlong),("nfev",ct.c_longlong),
              ("reached_rf",ct.c_double),("escape_rf",ct.c_double),("max_radius",ct.c_double),("state",ct.c_double*4)]


_DLL=None
def library():
    global _DLL
    if _DLL is None:
        _DLL=ct.CDLL(str(ROOT/"outputs/article_control_study/v6/build/dop853_n48.dll"))
        ptr=ct.POINTER(ct.c_double)
        _DLL.rf_integrate.argtypes=[ptr,ct.c_int,ct.c_double,ct.c_double,ct.c_double,ptr,
            ct.c_double,ct.c_double,ct.c_double,ct.c_double,ct.c_double,ct.c_int,ct.POINTER(Result)]
        _DLL.rf_integrate.restype=ct.c_int
        _DLL.rf_rhs.argtypes=[ptr,ct.c_int,ct.c_double,ct.c_double,ct.c_double,ct.c_double,ptr,ptr]
    return _DLL


def packed(model):
    return np.ascontiguousarray(np.column_stack((model.cosine.real,model.cosine.imag,model.sine.real,model.sine.imag)))


def compiled_segment(model,initial,start,end,*,rtol=2e-10,atol=2e-12,max_step_rf=1/64,samples_per_rf=4):
    y=np.ascontiguousarray(initial,dtype=float)
    if y.shape!=(4,) or not np.all(np.isfinite(y)) or not np.all(np.isfinite([start,end,rtol,atol,max_step_rf])) or end<=start or min(rtol,atol,max_step_rf)<=0 or samples_per_rf<1:
        raise ValueError("invalid compiled RF integration arguments")
    q=packed(model);out=Result();ptr=ct.POINTER(ct.c_double)
    library().rf_integrate(q.ctypes.data_as(ptr),len(q),model.coupling,model.phase_rad,model.aperture_rho,
        y.ctypes.data_as(ptr),start,end,rtol,atol,max_step_rf,samples_per_rf,ct.byref(out))
    status={0:"retained",1:"escaped",2:"numerical_error"}[out.status]
    result=SegmentResult(status,np.array(out.state),start,out.reached_rf,out.escape_rf if out.status==1 else None,
                         out.max_radius,out.nfev,"unresolved dense event or integration failure" if out.status==2 else "")
    return result,{"steps":out.steps,"hidden_exit":bool(out.hidden_exit)}


def compiled_rhs(model,state,time):
    q=packed(model);y=np.ascontiguousarray(state,dtype=float);out=np.empty(4);ptr=ct.POINTER(ct.c_double)
    library().rf_rhs(q.ctypes.data_as(ptr),len(q),model.coupling,model.phase_rad,model.aperture_rho,time,
                     y.ctypes.data_as(ptr),out.ctypes.data_as(ptr))
    return out
