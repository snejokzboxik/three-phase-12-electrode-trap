"""Held-out radii/phases, ABC/ACB and direct native-P4 control validation.

N48 panel: r=4.5/5 mm x RF phase=0/90 deg x R+/R-/D x constant/compensated.
Selected native panel: r=5 mm, phase=90 deg; R+ at h50/h35, D at h50.
The native force retains whole-step element ownership checks, without nudges.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np

from run_acceptance_v12 import _load_q,MASS,E_CHARGE,FREQUENCY,OMEGA,LENGTH
from run_article_control_pilot import write_json,sha
from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel
from three_phase_trap.rf_reconstruction import HarmonicQuadratures
from three_phase_trap.micromotion import matched_full_state,recover_slow_state
from three_phase_trap.rf_control import RFDrive,ControlledRFModel,integrate_control_trace_segment

OUT=ROOT/"outputs/article_control_study/v3"
_NATIVE=None
_TRAP=None


def quadratures(scheme,mesh):
    q,source=_load_q(mesh,"C" if scheme=="D" else "A")
    if scheme=="R_minus":
        # Reversing ABC changes Im(H), hence only the cosine quadrature.
        q=HarmonicQuadratures(-q.cosine,q.sine.copy(),q.reference_radius)
    return q,source


def model_for(scheme,mesh):
    q,source=quadratures(scheme,mesh)
    return DimensionlessRFModel.from_physical(q.cosine,q.sine,charge_c=E_CHARGE,mass_kg=MASS,
             voltage_v=250.,omega_rad_s=OMEGA,length_m=LENGTH,reference_radius_m=q.reference_radius,
             aperture_m=LENGTH,name=f"{scheme}_h{mesh}"),source


def sector_path(scheme,mesh):
    if scheme=="D":
        return ROOT/f"outputs/octupole_comparison_home/confinement_maps_v11/fields/h{mesh}_P4_C/sector_solution.npz"
    return ROOT/f"outputs/abc_validation/direct_fem_validation/v2/h{mesh}_P4/sector_solution.npz"


def native_field(scheme,mesh):
    global _NATIVE,_TRAP
    key=(scheme,mesh)
    if _NATIVE is not None and _NATIVE[0]==key:
        return _NATIVE[1]
    from three_phase_trap.direct_fem import SectorSolution,DirectFEMRF,RHO
    from three_phase_trap.gmsh_mesh import load_gmsh_mesh
    _NATIVE=None
    if _TRAP is None or _TRAP[0]!=mesh:
        _TRAP=(mesh,load_gmsh_mesh(ROOT/f"outputs/meshes/gmsh_{mesh}um/trap.msh"))
    sector=SectorSolution.load(sector_path(scheme,mesh))
    rotation=-1.+0j if scheme=="D" else RHO
    if scheme=="R_minus":
        sector=SectorSolution(sector.points,sector.triangles,sector.coefficients.conj(),sector.degree,{})
        rotation=rotation.conjugate()
    field=DirectFEMRF(sector,_TRAP[1],amplitude=1.,rotation_factor=rotation)
    _NATIVE=(key,field)
    return field


def prepare(scheme,radius_mm,phase_deg,protocol,*,mesh=50,backend="N48",probe=False):
    q,source=quadratures(scheme,mesh)
    calibration=json.loads((ROOT/"outputs/article_control_study/v2/baseline_periods.json").read_text(encoding="utf-8"))
    common=calibration["periods"]["D"]["full_period_s"]*(4/radius_mm)**4
    horizon=8*common
    start,duration=common,5*common
    if probe:
        horizon,start,duration=2/FREQUENCY,.2/FREQUENCY,1/FREQUENCY
    # Shared output grid for direct and reconstructed force comparisons.
    horizon=math.ceil(horizon*FREQUENCY*32)/(FREQUENCY*32)
    phase=np.deg2rad(phase_deg)
    drive=RFDrive(FREQUENCY,250.,final_frequency_hz=.8*FREQUENCY if protocol=="compensated" else None,
                  ramp_start_s=start,ramp_duration_s=duration,voltage_frequency_power=1 if protocol=="compensated" else 0,
                  phase_rad=phase)
    position=radius_mm*1e-3*np.array([np.cos(np.pi/8),np.sin(np.pi/8)])
    field=HarmonicQuadratures(250*q.cosine,250*q.sine,q.reference_radius)
    initial=matched_full_state(field,position,np.zeros(2),E_CHARGE,MASS,OMEGA,phase)
    recovered=recover_slow_state(field,initial,E_CHARGE,MASS,OMEGA,phase)
    native_sources={}
    if backend=="native":
        sector=sector_path(scheme,mesh)
        native_sources={"sector":str(sector.relative_to(ROOT)),"sector_sha256":sha(sector),
                        "mesh":f"outputs/meshes/gmsh_{mesh}um/trap.msh",
                        "mesh_sha256":sha(ROOT/f"outputs/meshes/gmsh_{mesh}um/trap.msh")}
        if scheme!="D":
            complete=json.loads((sector.parent/"complete.json").read_text(encoding="utf-8"))
            if native_sources["sector_sha256"]!=complete["artifacts"]["sector_solution.npz"]:
                raise ValueError("native sector cache checksum mismatch")
            if native_sources["mesh_sha256"]!=complete["signature"]["full_mesh_sha256"]:
                raise ValueError("native full mesh checksum mismatch")
        else:
            validation=json.loads((sector.parent/"validation.json").read_text(encoding="utf-8"))
            if native_sources["sector_sha256"]!=validation["sector_sha256"]:
                raise ValueError("antiphase native sector checksum mismatch")
    config={"scheme":scheme,"radius_mm":radius_mm,"phase_deg":phase_deg,"protocol":protocol,
            "mesh_um":mesh,"backend":backend,"probe":probe,"horizon_s":horizon,"ramp_start_s":start,
            "ramp_duration_s":duration,"tail_start_s":start+duration,"timing_reference_period_s":common,
            "timing_scope":"D period measured at 4 mm, leading r^-4 rescaling for prospective scheduling; no new-period fit",
            "drive":asdict(drive),"reference_frequency_Hz":FREQUENCY,"reference_voltage_V":250.,
            "mass_kg":MASS,"charge_C":E_CHARGE,"length_m":LENGTH,
            "slow_initial_position_m":position.tolist(),"matched_initial_full_SI":initial.tolist(),
            "matched_initial_fixed_reference":(initial/np.array([LENGTH,LENGTH,LENGTH*OMEGA,LENGTH*OMEGA])).tolist(),
            "matching_position_residual_m":float(np.linalg.norm(recovered[:2]-position)),
            "matching_velocity_residual_m_s":float(np.linalg.norm(recovered[2:])),
            "source_field":str(source.relative_to(ROOT)),"source_sha256":sha(source),"native_sources":native_sources,
            "steps_per_fast_cycle":64,"samples_per_reference_cycle":32,"segment_reference_cycles":100,
            "native_rtol":2e-11,"native_atol_SI":[2e-15,2e-15,2e-11,2e-11],"N48_rtol":2e-10,"N48_atol":2e-12,
            "calibration_sha256":sha(ROOT/"outputs/article_control_study/v2/baseline_periods.json"),
            "kernel_sha256":{p:sha(ROOT/p) for p in ("src/three_phase_trap/rf_control.py",
                 "src/three_phase_trap/dimensionless_dynamics_v12.py","src/three_phase_trap/micromotion.py",
                 "src/three_phase_trap/native_rf_control.py","src/three_phase_trap/direct_fem.py",
                 "src/three_phase_trap/direct_fem_dynamics.py","src/three_phase_trap/audited_rf.py")}}
    key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    return {"key":key,"config":config,"folder":str((OUT/"runs"/key).relative_to(ROOT))}


def execute(job):
    cfg,key=job["config"],job["key"]
    folder=ROOT/job["folder"]
    folder.mkdir(parents=True,exist_ok=True)
    config_path=folder/"config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8"))!=cfg:
        raise ValueError("stage-3 immutable config mismatch")
    write_json(config_path,cfg)
    if sha(ROOT/cfg["source_field"])!=cfg["source_sha256"]:
        raise ValueError("N48 source changed")
    checkpoint=folder/"checkpoint.json"
    if checkpoint.exists():
        saved=json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved["config_hash"]!=key:
            raise ValueError("checkpoint fingerprint mismatch")
        for segment in saved["segments"]:
            if sha(folder/segment["file"])!=segment["sha256"]:
                raise ValueError("dense segment missing or changed")
    else:
        saved={"config_hash":key,"state":cfg["matched_initial_fixed_reference"],"reached_reference_cycles":0.,
               "status":"retained","complete":False,"segments":[],"nfev":0,"wall_s":0.,"sampled_max_radius_rho":0.,
               "native_crossings":0,"native_checked_steps":0,"native_minimum_bound":None,"load_wall_s":0.}
    if saved["complete"]:
        return {"folder":job["folder"],"key":key,"status":saved["status"],"backend":cfg["backend"],"wall_s":saved["wall_s"]}
    base,_=model_for(cfg["scheme"],cfg["mesh_um"])
    drive=RFDrive(**cfg["drive"])
    model=ControlledRFModel(base,drive,FREQUENCY,250.)
    native=None
    if cfg["backend"]=="native":
        clock=time.perf_counter()
        for name in ("sector","mesh"):
            if sha(ROOT/cfg["native_sources"][name])!=cfg["native_sources"][name+"_sha256"]:
                raise ValueError("native input checksum mismatch")
        native=native_field(cfg["scheme"],cfg["mesh_um"])
        saved["load_wall_s"]+=time.perf_counter()-clock
        q,_=quadratures(cfg["scheme"],cfg["mesh_um"])
        angles=(np.arange(48)+.317)*2*np.pi/48
        points=cfg["radius_mm"]*1e-3*np.column_stack((np.cos(angles),np.sin(angles)))
        _,ec,es=native.sample(points)
        qc,qs=q.field_quadratures(points)
        discrepancy=float(np.linalg.norm(np.column_stack((ec-qc,es-qs)))/np.linalg.norm(np.column_stack((ec,es))))
        if discrepancy>.001:
            raise ValueError(f"native/N48 quadrature discrepancy too large: {discrepancy}")
        saved["native_N48_ring_relative_rms"]=discrepancy
        write_json(checkpoint,saved)
    horizon=cfg["horizon_s"]*FREQUENCY
    units=np.array([LENGTH,LENGTH,LENGTH*OMEGA,LENGTH*OMEGA])
    while not saved["complete"]:
        start=saved["reached_reference_cycles"]
        stop=min(horizon,start+cfg["segment_reference_cycles"])
        clock=time.perf_counter()
        if native is None:
            result=integrate_control_trace_segment(model,saved["state"],start,stop)
            cycles,states,status,nfev=result.reference_cycles,result.states,result.status,result.nfev
            sampled_max=result.sampled_max_radius_rho
            diagnostics=None
        else:
            from three_phase_trap.native_rf_control import integrate_native_control
            def heartbeat(data):
                print(f"native {cfg['scheme']} h{cfg['mesh_um']} {cfg['protocol']}: {data['time_s']*FREQUENCY:.1f}/{horizon:.1f} RF, crossings={data['crossings']}",flush=True)
            result=integrate_native_control(native,np.asarray(saved["state"])*units,E_CHARGE,MASS,drive,
                       start/FREQUENCY,stop/FREQUENCY,rtol=cfg["native_rtol"],atol=cfg["native_atol_SI"],progress=heartbeat)
            cycles,states=result.run.time*FREQUENCY,result.run.states/units
            status,nfev="retained",result.run.nfev
            sampled_max=float(np.linalg.norm(states[:,:2],axis=1).max())
            diagnostics=result.diagnostics
            saved["native_crossings"]+=diagnostics["crossings"]
            saved["native_checked_steps"]+=diagnostics["checked_steps"]
            saved["native_minimum_bound"]=min(diagnostics["minimum_barycentric_bound"],
                           diagnostics["minimum_barycentric_bound"] if saved["native_minimum_bound"] is None else saved["native_minimum_bound"])
        relative=f"segments/{len(saved['segments']):05d}.npz"
        path=folder/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix(".npz.tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream,reference_cycles=cycles,states=states)
        tmp.replace(path)
        saved["segments"].append({"file":relative,"sha256":sha(path),"start_reference_cycles":start,
                                  "end_reference_cycles":float(cycles[-1]),"native_diagnostics":diagnostics})
        saved.update(state=states[-1].tolist(),reached_reference_cycles=float(cycles[-1]),status=status,
                     nfev=saved["nfev"]+nfev,wall_s=saved["wall_s"]+time.perf_counter()-clock,
                     sampled_max_radius_rho=max(saved["sampled_max_radius_rho"],sampled_max))
        saved["complete"]=status=="escaped" or saved["reached_reference_cycles"]>=horizon-1e-9
        write_json(checkpoint,saved)
        if len(saved["segments"])%5==1 or saved["complete"]:
            print(f"{cfg['backend']} {cfg['scheme']} r{cfg['radius_mm']} p{cfg['phase_deg']} h{cfg['mesh_um']} {cfg['protocol']}: {cycles[-1]:.1f}/{horizon:.1f} RF {status}",flush=True)
    return {"folder":job["folder"],"key":key,"status":saved["status"],"backend":cfg["backend"],
            "wall_s":saved["wall_s"],"load_wall_s":saved["load_wall_s"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("probe","main","native"),required=True)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    if args.workers<1 or args.workers>4:
        parser.error("workers must be 1..4")
    if args.stage=="probe":
        jobs=[prepare(s,5.,90.,"compensated",backend=b,probe=True) for s in ("R_plus","D") for b in ("native","N48")]
    elif args.stage=="main":
        jobs=[prepare(s,r,p,protocol) for r in (4.5,5.) for p in (0.,90.)
              for s in ("R_plus","R_minus","D") for protocol in ("constant","compensated")]
        jobs += [prepare(s,5.,90.,p,mesh=35) for s in ("R_plus","D") for p in ("constant","compensated")]
    else:
        jobs=[prepare(s,5.,90.,p,mesh=m,backend="native") for s,m in (("R_plus",50),("R_plus",35),("D",50))
              for p in ("constant","compensated")]
    index={"stage":args.stage,"jobs":jobs,"scope":"prospective held-out conditions; not a random ensemble"}
    index_path=OUT/f"{args.stage}_index.json"
    if index_path.exists():
        old=json.loads(index_path.read_text(encoding="utf-8"))
        if old!=index:
            def active_config(job):
                cfg=dict(job["config"])
                if cfg["backend"]=="N48":
                    # Optional native code is not imported by this backend.
                    # Retain historical fingerprints after native-only fixes,
                    # but never reuse a run after its active force/IC changed.
                    cfg["kernel_sha256"]={p:h for p,h in cfg["kernel_sha256"].items()
                        if p.rsplit("/",1)[-1] not in ("native_rf_control.py","direct_fem.py",
                                                       "direct_fem_dynamics.py","audited_rf.py")}
                return cfg
            if (old.get("stage")!=args.stage or len(old["jobs"])!=len(jobs)
                    or any(active_config(a)!=active_config(b) for a,b in zip(old["jobs"],jobs))):
                raise ValueError("existing stage-3 active configuration differs; use a new version")
            index,jobs=old,old["jobs"]
    write_json(index_path,index)
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(execute,j) for j in jobs]
        for future in as_completed(futures):
            results.append(future.result())
    write_json(OUT/f"{args.stage}_completion.json",{"all_completed":len(results)==len(jobs),"results":results})
    print(f"Stage {args.stage}: {len(results)}/{len(jobs)} completed",flush=True)


if __name__=="__main__":
    main()
