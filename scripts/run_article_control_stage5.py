"""Finite AM frequency/depth map and prospectively selected validation panel."""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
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
from three_phase_trap.amplitude_modulation import AMPulseDrive
from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel
from three_phase_trap.rf_reconstruction import HarmonicQuadratures
from three_phase_trap.rf_control import ControlledRFModel,integrate_control_trace_segment
from three_phase_trap.micromotion import matched_full_state

OUT=ROOT/"outputs/article_control_study/v5"
RATIOS=(1.,1.5,1.8,2.,2.2,2.5,3.,4.)
DEPTHS=(.01,.05,.15)
SOURCES=("src/three_phase_trap/rf_control.py","src/three_phase_trap/dimensionless_dynamics_v12.py",
         "src/three_phase_trap/micromotion.py","src/three_phase_trap/amplitude_modulation.py",
         "scripts/run_article_control_stage5.py")


def get_field(scheme,mesh):
    return quadratures("R_plus" if scheme=="R" else "D",mesh)


def prepare(scheme,kind,depth=0.,ratio=0.,*,radius=4.,rf_phase=0.,am_phase=-math.pi/2,
            plateau=4.,mesh=50,steps=64,role=None,selection_sha=None,short_probe=False):
    calibration=ROOT/"outputs/article_control_study/v2/baseline_periods.json"
    measured=json.loads(calibration.read_text())["periods"][scheme]["full_period_s"]
    T=measured*(4/radius)**(2 if scheme=="R" else 4)
    drive=AMPulseDrive(depth,ratio/T,T,.5*T,plateau*T,am_phase,
                       "power" if kind=="power" else "am",phase_rad=math.radians(rf_phase))
    horizon=drive.pulse_end_s+2*T
    if short_probe:
        horizon=2/FREQUENCY
    horizon=math.ceil(horizon*FREQUENCY*32)/(FREQUENCY*32)
    q,source=get_field(scheme,mesh)
    position=radius*1e-3*np.array([np.cos(np.pi/8),np.sin(np.pi/8)])
    field=HarmonicQuadratures(250*q.cosine,250*q.sine,q.reference_radius)
    initial=matched_full_state(field,position,np.zeros(2),E_CHARGE,MASS,OMEGA,drive.phase_rad)
    config={"scheme":scheme,"kind":kind,"depth":depth,"frequency_ratio":ratio,
        "radius_mm":radius,"rf_phase_deg":rf_phase,"am_phase_rad":am_phase,"plateau_periods":plateau,
        "mesh_um":mesh,"steps_per_fast_cycle":steps,"role":role or kind,"short_probe":short_probe,
        "drive":asdict(drive),"reference_period_s":T,"period_source_4mm_s":measured,
        "period_scope":"measured at 4 mm; leading radial scaling elsewhere, not refitted to AM data",
        "horizon_s":horizon,"tail_start_s":drive.pulse_end_s,"length_m":LENGTH,
        "mass_kg":MASS,"charge_C":E_CHARGE,"reference_frequency_Hz":FREQUENCY,
        "matched_initial_full_SI":initial.tolist(),"slow_initial_position_m":position.tolist(),
        "matched_initial_fixed_reference":(initial/[LENGTH,LENGTH,LENGTH*OMEGA,LENGTH*OMEGA]).tolist(),
        "source_field":source.relative_to(ROOT).as_posix(),"source_sha256":sha(source),
        "calibration_sha256":sha(calibration),"selection_sha256":selection_sha,
        "rtol":2e-10,"atol":2e-12,"samples_per_reference_cycle":32,"segment_reference_cycles":100,
        "kernel_sha256":{p:sha(ROOT/p) for p in SOURCES}}
    config=json.loads(json.dumps(config))
    key=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    return {"key":key,"folder":(OUT/"runs"/key).relative_to(ROOT).as_posix(),"config":config}


def verify(cfg):
    for path,digest in cfg["kernel_sha256"].items():
        if sha(ROOT/path)!=digest:
            raise ValueError("active code changed: "+path)
    if sha(ROOT/cfg["source_field"])!=cfg["source_sha256"]:
        raise ValueError("field changed")


def execute(job):
    cfg,key=job["config"],job["key"]
    verify(cfg)
    folder=ROOT/job["folder"];folder.mkdir(parents=True,exist_ok=True)
    cfgpath=folder/"config.json"
    if cfgpath.exists() and json.loads(cfgpath.read_text())!=cfg:
        raise ValueError("immutable configuration mismatch")
    write_json(cfgpath,cfg)
    cp=folder/"checkpoint.json"
    if cp.exists():
        saved=json.loads(cp.read_text())
        if saved["config_hash"]!=key:
            raise ValueError("checkpoint fingerprint mismatch")
        for segment in saved["segments"]:
            if sha(folder/segment["file"])!=segment["sha256"]:
                raise ValueError("dense segment missing/changed")
    else:
        saved={"config_hash":key,"state":cfg["matched_initial_fixed_reference"],"status":"retained",
            "complete":False,"reached_reference_cycles":0.,"segments":[],"nfev":0,"wall_s":0.,
            "sampled_max_radius_rho":0.,"exit_time_s":None}
    if saved["complete"]:
        return {"key":key,"status":saved["status"],"wall_s":saved["wall_s"]}
    q,_=get_field(cfg["scheme"],cfg["mesh_um"])
    base=DimensionlessRFModel.from_physical(q.cosine,q.sine,charge_c=E_CHARGE,mass_kg=MASS,
        voltage_v=250.,omega_rad_s=OMEGA,length_m=LENGTH,reference_radius_m=q.reference_radius,
        aperture_m=LENGTH,name=cfg["scheme"])
    model=ControlledRFModel(base,AMPulseDrive(**cfg["drive"]),FREQUENCY,250.)
    horizon=cfg["horizon_s"]*FREQUENCY
    while not saved["complete"]:
        start=saved["reached_reference_cycles"];stop=min(horizon,start+100)
        clock=time.perf_counter()
        result=integrate_control_trace_segment(model,saved["state"],start,stop,
            steps_per_fast_cycle=cfg["steps_per_fast_cycle"],samples_per_reference_cycle=32,
            rtol=cfg["rtol"],atol=cfg["atol"])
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
        if result.status=="escaped":
            saved["exit_time_s"]=float(result.reference_cycles[-1]/FREQUENCY)
        write_json(cp,saved)
        if len(saved["segments"])%15==1 or saved["complete"]:
            print(f"{cfg['scheme']} {cfg['role']} m{cfg['depth']} a{cfg['frequency_ratio']} h{cfg['mesh_um']} s{cfg['steps_per_fast_cycle']}: {saved['reached_reference_cycles']:.1f}/{horizon:.1f} {saved['status']}",flush=True)
    return {"key":key,"status":saved["status"],"wall_s":saved["wall_s"]}


def selection():
    path=OUT/"map_metrics.csv"
    with path.open(newline="",encoding="utf-8") as stream:
        rows=list(csv.DictReader(stream))
    selected={}
    for scheme in ("R","D"):
        panel=[r for r in rows if r["scheme"]==scheme and r["role"]=="map" and float(r["depth"])==.05]
        if len(panel)!=len(RATIOS):
            raise ValueError("complete discovery grid required")
        escaped=[r for r in panel if r["status"]=="escaped"]
        if escaped:
            row=min(escaped,key=lambda r:(float(r["exit_time_s"]),float(r["frequency_ratio"])))
        else:
            row=max(panel,key=lambda r:(float(r["energy_excess_vs_power"]),-float(r["frequency_ratio"])))
        selected[scheme]=float(row["frequency_ratio"])
    result={"frequency_ratios":selected,"depth":.05,"map_metrics_sha256":sha(path),
        "rule":"depth .05: earliest escape if any; else largest signed energy excess over power control; lower frequency breaks ties"}
    frozen=OUT/"selection.json"
    if frozen.exists() and json.loads(frozen.read_text())!=result:
        raise ValueError("discovery selection changed")
    write_json(frozen,result)
    return result,sha(frozen)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("probe","map","validation"),required=True)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    if not 1<=args.workers<=8:
        parser.error("workers must be 1..8")
    jobs=[]
    if args.stage=="probe":
        jobs=[prepare(s,"am",.05,2.,role="probe",short_probe=True) for s in ("R","D")]
    elif args.stage=="map":
        for scheme in ("R","D"):
            jobs.append(prepare(scheme,"constant"))
            jobs += [prepare(scheme,"power",m) for m in DEPTHS]
            jobs += [prepare(scheme,"am",m,a,role="map") for m in DEPTHS for a in RATIOS]
    else:
        chosen,digest=selection()
        for scheme in ("R","D"):
            a=chosen["frequency_ratios"][scheme]
            common={"selection_sha":digest}
            jobs += [prepare(scheme,"am",.05,a,am_phase=p,role="am_phase",**common) for p in (0.,math.pi/2,math.pi)]
            for role,kwargs in (("rf_phase",{"rf_phase":90.}),("radius",{"radius":4.5}),("duration",{"plateau":8.})):
                jobs += [prepare(scheme,"am",.05,a,role=role,**kwargs,**common),
                         prepare(scheme,"constant",role="validation_constant",**kwargs,**common),
                         prepare(scheme,"power",.05,role="validation_power",**kwargs,**common)]
            jobs += [prepare(scheme,"am",.05,a,mesh=35,role="mesh",**common),
                     prepare(scheme,"am",.05,a,steps=128,role="step",**common)]
    index={"stage":args.stage,"jobs":jobs,"scope":"finite AM response; scheme-specific slow time, no ensemble advantage claim"}
    path=OUT/f"{args.stage}_index.json"
    if path.exists() and json.loads(path.read_text())!=index:
        raise ValueError("immutable stage index differs")
    write_json(path,index)
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        ordered=sorted(jobs,key=lambda j:j["config"]["horizon_s"]*j["config"]["steps_per_fast_cycle"],reverse=True)
        for future in as_completed([pool.submit(execute,j) for j in ordered]):
            results.append(future.result())
    write_json(OUT/f"{args.stage}_completion.json",{"cases":len(results),"retained":sum(r["status"]=="retained" for r in results),"results":results})
    print(f"Completed {args.stage}: {len(results)}/{len(jobs)}",flush=True)


if __name__=="__main__":
    main()
