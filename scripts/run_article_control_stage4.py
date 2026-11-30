"""Frozen panel for the parameter-derivative angular response test."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
import hashlib,json,math,os
from pathlib import Path
import sys,time
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from run_article_control_stage3 import quadratures
from run_article_control_pilot import sha,write_json
from run_acceptance_v12 import MASS,E_CHARGE,FREQUENCY,OMEGA,LENGTH
from three_phase_trap.chirped_effective import CompensatedSchedule
from three_phase_trap.rf_reconstruction import HarmonicQuadratures
from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel
from three_phase_trap.rf_control import ControlledRFModel,integrate_control_trace_segment
from three_phase_trap.micromotion import matched_full_state

OUT=ROOT/"outputs/article_control_study/v4"
RUNNER="scripts/run_article_control_stage4.py"
ORIGINAL_RUNNER=OUT/"source_snapshot/run_article_control_stage4_original.py.txt"


def verify_sources(cfg):
    """Return whether an exactly archived original runner is referenced."""
    archived=False
    for p,digest in cfg["kernel_sha256"].items():
        if sha(ROOT/p)==digest:
            continue
        if p==RUNNER and ORIGINAL_RUNNER.exists() and sha(ORIGINAL_RUNNER)==digest:
            archived=True
        else:
            raise ValueError("active source changed: "+p)
    return archived


def field(variant,mesh=50):
    q,source=quadratures("R_plus",mesh)
    if variant!="N48":
        last=4 if variant=="m4" else 8
        c,s=np.zeros(last+1,complex),np.zeros(last+1,complex)
        for n in (4,) if variant=="m4" else (4,8):
            c[n],s[n]=q.cosine[n],q.sine[n]
        q=HarmonicQuadratures(c,s,q.reference_radius)
    return q,source


def period():
    return json.loads((ROOT/"outputs/article_control_study/v2/baseline_periods.json").read_text())["periods"]["R"]["full_period_s"]


def prepare(variant,protocol,k=0.,mesh=50,steps=64,role="main"):
    T=period()
    initial=80000. if protocol in ("constant80","up") else 100000.
    legs=[]
    if protocol in ("down","up","cycle"):
        final=100000. if protocol=="up" else 80000.
        legs=[(2*T,k*T,final)]
        tail_start=(2+k)*T
        if protocol=="cycle":
            legs.append(((4+k)*T,k*T,100000.))
            tail_start=(4+2*k)*T
        horizon=tail_start+4*T
    else:
        tail_start=2*T
        horizon=21*T
    horizon=math.ceil(horizon*FREQUENCY*32)/(FREQUENCY*32)
    drive=CompensatedSchedule(initial,tuple(legs))
    q,source=field(variant,mesh)
    angle=np.pi/8
    slow=np.r_[.004*np.array([np.cos(angle),np.sin(angle)]),0.,0.]
    u=drive.amplitude(0.)
    full=matched_full_state(HarmonicQuadratures(q.cosine*u,q.sine*u,q.reference_radius),
                             slow[:2],slow[2:],E_CHARGE,MASS,2*np.pi*initial,0.)
    config={"variant":variant,"scheme":"R_plus","protocol":protocol,"ramp_periods":k,"mesh_um":mesh,
        "steps_per_fast_cycle":steps,"role":role,"drive":asdict(drive),"reference_frequency_Hz":FREQUENCY,
        "reference_period_s":T,"horizon_s":horizon,"tail_start_s":tail_start,"length_m":LENGTH,
        "mass_kg":MASS,"charge_C":E_CHARGE,"slow_initial_SI":slow.tolist(),"matched_initial_full_SI":full.tolist(),
        "matched_initial_fixed_reference":(full/[LENGTH,LENGTH,LENGTH*OMEGA,LENGTH*OMEGA]).tolist(),
        "source_field":source.relative_to(ROOT).as_posix(),"source_sha256":sha(source),
        "rtol":2e-10,"atol":2e-12,"samples_per_reference_cycle":32,"segment_reference_cycles":100,
        "kernel_sha256":{p:sha(ROOT/p) for p in ("src/three_phase_trap/rf_control.py",
             "src/three_phase_trap/dimensionless_dynamics_v12.py","src/three_phase_trap/micromotion.py",
             "src/three_phase_trap/chirped_effective.py","scripts/run_article_control_stage4.py")}}
    # Dataclass tuples serialize as JSON lists; compare the serialized schema.
    config=json.loads(json.dumps(config))
    key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    return {"key":key,"folder":(OUT/"runs"/key).relative_to(ROOT).as_posix(),"config":config}


def execute(job):
    cfg,key=job["config"],job["key"]
    folder=ROOT/job["folder"];folder.mkdir(parents=True,exist_ok=True)
    archived_runner=verify_sources(cfg)
    q,source=field(cfg["variant"],cfg["mesh_um"])
    if sha(source)!=cfg["source_sha256"]:
        raise ValueError("field changed")
    cp=folder/"checkpoint.json"
    if (folder/"config.json").exists() and json.loads((folder/"config.json").read_text())!=cfg:
        raise ValueError("immutable config differs")
    write_json(folder/"config.json",cfg)
    if cp.exists():
        saved=json.loads(cp.read_text())
        if saved["config_hash"]!=key:
            raise ValueError("checkpoint fingerprint differs")
        for segment in saved["segments"]:
            if sha(folder/segment["file"])!=segment["sha256"]:
                raise ValueError("segment missing/changed")
    else:
        saved={"config_hash":key,"state":cfg["matched_initial_fixed_reference"],"status":"retained",
            "complete":False,"reached_reference_cycles":0.,"segments":[],"nfev":0,"wall_s":0.,"sampled_max_radius_rho":0.}
    if archived_runner and not saved["complete"]:
        raise ValueError("unfinished run requires its original runner; do not mix versions")
    base=DimensionlessRFModel.from_physical(q.cosine,q.sine,charge_c=E_CHARGE,mass_kg=MASS,
        voltage_v=250.,omega_rad_s=OMEGA,length_m=LENGTH,reference_radius_m=q.reference_radius,
        aperture_m=LENGTH,name=cfg["variant"])
    model=ControlledRFModel(base,CompensatedSchedule(**cfg["drive"]),FREQUENCY,250.)
    horizon=cfg["horizon_s"]*FREQUENCY
    while not saved["complete"]:
        start=saved["reached_reference_cycles"];stop=min(horizon,start+100)
        clock=time.perf_counter()
        result=integrate_control_trace_segment(model,saved["state"],start,stop,
            steps_per_fast_cycle=cfg["steps_per_fast_cycle"],samples_per_reference_cycle=32,rtol=cfg["rtol"],atol=cfg["atol"])
        relative=f"segments/{len(saved['segments']):05d}.npz"
        path=folder/relative;path.parent.mkdir(exist_ok=True)
        temporary=path.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream,reference_cycles=result.reference_cycles,states=result.states)
        temporary.replace(path)
        saved["segments"].append({"file":relative,"sha256":sha(path)})
        saved.update(state=result.states[-1].tolist(),status=result.status,
            reached_reference_cycles=float(result.reference_cycles[-1]),nfev=saved["nfev"]+result.nfev,
            wall_s=saved["wall_s"]+time.perf_counter()-clock,
            sampled_max_radius_rho=max(saved["sampled_max_radius_rho"],result.sampled_max_radius_rho))
        saved["complete"]=result.status!="retained" or saved["reached_reference_cycles"]>=horizon-1e-9
        write_json(cp,saved)
        if len(saved["segments"])%10==1 or saved["complete"]:
            print(f"{cfg['variant']} {cfg['protocol']} k{cfg['ramp_periods']} h{cfg['mesh_um']} s{cfg['steps_per_fast_cycle']}: {saved['reached_reference_cycles']:.1f}/{horizon:.1f} {saved['status']}",flush=True)
    return {"key":key,"status":saved["status"],"wall_s":saved["wall_s"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if not 1<=args.workers<=4:
        parser.error("workers must be 1..4")
    protocols=[("constant100",0.),("constant80",0.),("down",1.),("down",5.),("down",15.),
               ("up",1.),("up",5.),("cycle",1.),("cycle",5.)]
    jobs=[prepare(v,p,k) for v in ("m4","N48") for p,k in protocols]
    jobs += [prepare("m4_m8",p,k) for p,k in protocols if p.startswith("constant") or k==5.]
    jobs += [prepare("N48","down",5.,35,64,"mesh"),prepare("N48","down",5.,50,128,"step"),
             prepare("m4","down",5.,50,128,"step"),prepare("N48","cycle",5.,50,128,"step")]
    index={"jobs":jobs,"scope":"fixed r4mm phase0 ABC panel; prediction coefficients unfitted"}
    path=OUT/"index.json"
    if path.exists():
        old=json.loads(path.read_text())
        if old!=index:
            def physical_config(job):
                cfg=json.loads(json.dumps(job["config"]))
                cfg["kernel_sha256"].pop(RUNNER,None)
                return cfg
            if (len(old["jobs"])!=len(jobs) or old["scope"]!=index["scope"]
                    or any(physical_config(a)!=physical_config(b) for a,b in zip(old["jobs"],jobs))):
                raise ValueError("frozen physical configuration differs")
            # This compatibility is read-only for trajectories: execute refuses
            # unfinished checkpoints if they reference the archived runner.
            for job in old["jobs"]:
                verify_sources(job["config"])
            index,jobs=old,old["jobs"]
    write_json(path,index)
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(execute,j) for j in jobs]):
            results.append(future.result())
    write_json(OUT/"completion.json",{"cases":len(results),"all_retained":all(r["status"]=="retained" for r in results),"results":results})
    print(f"Completed {len(results)}/{len(jobs)}",flush=True)


if __name__=="__main__":
    main()
