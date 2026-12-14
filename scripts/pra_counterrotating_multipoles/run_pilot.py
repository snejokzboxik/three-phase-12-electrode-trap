"""V5 stage C: immutable launch preparation, resumable RF pilot and independent controls.

No stage D grid is launched here. --limit supports a balanced benchmark that
is retained as part of the 5632-outcome pilot. Completed exits are absorbing.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts/pra_counterrotating_multipoles/theory")]
from three_phase_trap.counterrotating import (ideal_model,centre_to_lab,lab_to_centre,
    polar_reference_acceleration,global_map_deformation_bound)
from three_phase_trap.compiled_acceptance import compiled_segment,compiled_rhs,library,packed
from acceptance_integral import energy_margin,classify_margin
from reference_rf import reference_segment

BASE=ROOT/"outputs/pra_counterrotating_multipoles/v5"
OUT=BASE/"pilot"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode(value):
    return (json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def csv_data(rows):
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader();writer.writerows(rows)
    return stream.getvalue().encode()


def atomic_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    temp.write_bytes(encode(value))
    os.replace(temp,path)


def source_files():
    return [ROOT/"src/three_phase_trap/counterrotating.py",Path(__file__),
            ROOT/"scripts/pra_counterrotating_multipoles/reference_rf.py",
            ROOT/"src/three_phase_trap/compiled_acceptance.py",
            ROOT/"src/three_phase_trap/native/dop853_n48.cpp",
            ROOT/"outputs/article_control_study/v6/build/dop853_n48.dll"]


def frozen_write(files):
    for relative,data in files.items():
        path=OUT/relative
        if path.exists() and path.read_bytes()!=data:
            raise RuntimeError(f"Frozen pilot inputs differ: {relative}; preserve and version the changed study")
    for relative,data in files.items():
        path=OUT/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            path.write_bytes(data)


def prepare():
    spec=importlib.util.spec_from_file_location("stage_a",ROOT/"scripts/pra_counterrotating_multipoles/prepare_design.py")
    stage_a=importlib.util.module_from_spec(spec);spec.loader.exec_module(stage_a)
    if stage_a.check(BASE)["status"]!="PASS":
        raise RuntimeError("Stage A gate failed")
    gate=read_json(BASE/"analysis/theory/delivery_audit.json")
    if gate["status"]!="PASS" or read_json(BASE/"analysis/theory/theory_audit.json")["status"]!="PASS":
        raise RuntimeError("Stage B gate failed")
    # Verify the full B manifest, not just its status string.
    for relative,entry in read_json(BASE/"analysis/theory/MANIFEST_SHA256_theory.json").items():
        if sha(ROOT/relative)!=entry["sha256"]:
            raise RuntimeError(f"Stage B changed: {relative}")
    sources={p.relative_to(ROOT).as_posix():sha(p) for p in source_files()}
    allcases={r["case_id"]:r["identity"] for r in read_json(BASE/"canonical_cases.json")}
    requested=read_csv(BASE/"pilot.csv")
    ids=list(dict.fromkeys(r["case_id"] for r in requested))
    starts=read_csv(BASE/"starts/synthetic_unit_disk.csv")[:256]
    files={}
    cases=[]
    allstats=[]
    rng=np.random.default_rng(20261205)
    force_error=0.
    library()
    for cid in ids:
        identity=allcases[cid]
        field,params=identity["field"],identity["params"]
        p,n,beta,g=field["p"],field["n"],field["beta"],params["g"]
        model=ideal_model(p,n,beta,g,phase_rad=identity["phase_rad"])
        mode=dict(p=p,n=n,beta=beta,g=g,phase_rad=model.phase_rad,eta=params["eta"])
        coefficient=dict(cosine_real=model.cosine.real.tolist(),cosine_imag=model.cosine.imag.tolist(),
                         sine_real=model.sine.real.tolist(),sine_imag=model.sine.imag.tolist(),
                         coupling=model.coupling,aperture_rho=model.aperture_rho,phase_rad=model.phase_rad)
        actual_field_sha=hashlib.sha256(packed(model).tobytes()).hexdigest()
        rows=[]
        for r in starts:
            centre=np.array([float(r["x_R"]),float(r["y_R"]),
                             g*math.sqrt(params["eta"])*float(r["vx_unit"]),
                             g*math.sqrt(params["eta"])*float(r["vy_unit"])])
            lab,info=centre_to_lab(model,centre,0.)
            inverse=lab_to_centre(model,lab,0.)
            if inverse.status!="converged":
                raise RuntimeError(f"Unresolved launch inversion: {cid}/{r['id']}")
            inverse_error=float(np.max(abs(inverse.centre_state-centre)))
            if inverse_error>2e-12:
                raise RuntimeError("Micromotion round-trip target failed")
            margin=float(energy_margin(p,n or p+1,beta,centre[:2],centre[2:]/g))
            rows.append(dict(id=int(r["id"]),replicate=int(r["replicate"]),seed=int(r["seed"]),
                centre_x=centre[0],centre_y=centre[1],centre_vx_tau=centre[2],centre_vy_tau=centre[3],
                lab_x=lab[0],lab_y=lab[1],lab_vx_tau=lab[2],lab_vy_tau=lab[3],
                margin_Estar=margin,energetic_class=int(classify_margin(margin)),
                inverse_state_error=inverse_error,inverse_position_residual=inverse.residual_position,
                inverse_velocity_residual=inverse.residual_velocity,**info))
        for _ in range(24):
            xy=rng.normal(size=2);xy*=rng.uniform(.1,.999)/np.linalg.norm(xy)
            tau=rng.uniform(-30,30)
            expected=polar_reference_acceleration(p,n,beta,g,xy,tau,model.phase_rad)
            actual=compiled_rhs(model,np.r_[xy,[.01,-.02]],tau)[2:]
            force_error=max(force_error,float(np.max(abs(expected-actual))))
        starts_bytes=csv_data(rows)
        cfg=dict(schema_version=1,frozen_case_id=cid,mode=mode,field=coefficient,
                 field_sha256=actual_field_sha,starts_sha256=hashlib.sha256(starts_bytes).hexdigest(),
                 source_sha256=sources,start_RF=0.,horizon_RF=identity["horizon_RF"],
                 rtol=identity["rtol"],atol=identity["atol"],max_step_RF=identity["max_step_RF"],
                 segment_endpoints_RF=[250.,500.,750.,1000.],
                 launch_protocol="fixed_centre",points=256,velocity_unit="R*Omega",time_unit="RF_periods",
                 field_extension="existing production radial projection for trial stages outside aperture",
                 event="production whole-step Bernstein dense first outward crossing, floating point")
        config_sha=digest(cfg)
        files[f"cases/{cid}/config.json"]=encode(cfg)
        files[f"cases/{cid}/starts.csv"]=starts_bytes
        cases.append(dict(case_id=cid,config_sha256=config_sha,p=p,n=n,beta=beta,g=g,
                          points=256,map_bound=global_map_deformation_bound(p,n,beta,g)))
        allstats.extend(rows)
    if len(cases)!=22 or len(allstats)!=5632 or force_error>1e-12:
        raise RuntimeError("Pilot design or independent force check failed")
    # Compare helicity convention with the actual base n4+n8 FEM coefficients.
    f=read_json(BASE/"fields/legacy_fields.json")["P4_h50_R_n4n8"]
    c4=abs(complex(f["sine_real"][4],f["sine_imag"][4]));c8=abs(complex(f["sine_real"][8],f["sine_imag"][8]))
    from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel
    protocol=read_json(BASE/"configs/protocol.json")
    fem=DimensionlessRFModel(np.array(f["cosine_real"])+1j*np.array(f["cosine_imag"]),
                            np.array(f["sine_real"])+1j*np.array(f["sine_imag"]),protocol["kappa_R0"])
    ideal=ideal_model(4,8,2*c8/c4,protocol["g_ref"])
    fem_error=0.
    for _ in range(128):
        xy=rng.normal(size=2);xy*=rng.uniform(.2,.999)/np.linalg.norm(xy)
        tau=rng.uniform(0,2*math.pi)
        fem_error=max(fem_error,float(np.max(abs(fem.acceleration(xy,tau)-ideal.acceleration(xy,tau)))))
    if fem_error>1e-10:
        raise RuntimeError("Synthetic/FEM phase or amplitude convention failed")
    reference_jobs=[]
    for case in cases:
        if case["beta"]==.65892 or (case["beta"]==0 and case["p"] in (2,4)):
            rows=list(csv.DictReader(io.StringIO(files[f"cases/{case['case_id']}/starts.csv"].decode())))
            lo=min(rows,key=lambda r:float(r["margin_Estar"]))
            reference_jobs.append(dict(case_id=case["case_id"],id=int(lo["id"]),selection="min_analytic_margin_before_RF"))
            if case["p"]==4 and case["n"] in (8,12):
                hi=max(rows,key=lambda r:float(r["margin_Estar"]))
                reference_jobs.append(dict(case_id=case["case_id"],id=int(hi["id"]),selection="max_analytic_margin_before_RF"))
    preflight=dict(status="PASS",cases=cases,unique_cases=22,total_points=5632,
                   requested_rows=len(requested),stage_A_manifest_sha256=sha(BASE/"MANIFEST_SHA256.json"),
                   stage_B_manifest_sha256=sha(BASE/"analysis/theory/MANIFEST_SHA256_theory.json"),
                   sources=sources,force_max_absolute_error=force_error,
                   FEM_two_mode_convention_max_absolute_error=fem_error,
                   max_inverse_state_error=max(r["inverse_state_error"] for r in allstats),
                   max_inverse_position_residual=max(r["inverse_position_residual"] for r in allstats),
                   max_jacobian_condition=max(r["jacobian_condition"] for r in allstats),
                   max_local_d_xi_norm=max(r["d_xi_norm"] for r in allstats),
                   max_displacement_R=max(r["xi_norm"] for r in allstats),
                   global_disk_deformation_bound=max(r["map_bound"] for r in cases),
                   initial_exit_count=sum(r["initial_outside_aperture"] for r in allstats),
                   independent_references=reference_jobs,
                   cap64_ids_per_case=[0,1,254,255],
                   interpretation="one frozen scramble pilot; no confirmatory ensemble CI")
    files["preflight.json"]=encode(preflight)
    manifest={rel:dict(sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)) for rel,data in sorted(files.items())}
    files["MANIFEST_SHA256_inputs.json"]=encode(manifest)
    frozen_write(files)
    print(json.dumps({k:v for k,v in preflight.items() if k not in ("cases","sources","independent_references")},indent=2))


def check_inputs():
    preflight=read_json(OUT/"preflight.json")
    for relative,expected in read_json(OUT/"MANIFEST_SHA256_inputs.json").items():
        path=(OUT/relative).resolve()
        if not path.is_relative_to(OUT.resolve()) or sha(path)!=expected["sha256"]:
            raise RuntimeError(f"Pilot input changed: {relative}")
    for relative,expected in preflight["sources"].items():
        if sha(ROOT/relative)!=expected:
            raise RuntimeError(f"Pilot source changed: {relative}")
    if sha(BASE/"MANIFEST_SHA256.json")!=preflight["stage_A_manifest_sha256"] or sha(BASE/"analysis/theory/MANIFEST_SHA256_theory.json")!=preflight["stage_B_manifest_sha256"]:
        raise RuntimeError("Earlier-stage freeze changed")
    return preflight


def load_cases():
    preflight=check_inputs()
    result=[]
    for row in preflight["cases"]:
        cid=row["case_id"]
        cfg=read_json(OUT/f"cases/{cid}/config.json")
        if digest(cfg)!=row["config_sha256"]:
            raise RuntimeError("Case configuration hash differs")
        m=cfg["mode"]
        result.append((cid,cfg,ideal_model(m["p"],m["n"],m["beta"],m["g"],phase_rad=m["phase_rad"]),
                       read_csv(OUT/f"cases/{cid}/starts.csv")))
    return preflight,result


def run_job(folder,cid,cfg,model,start):
    identifier=int(start["id"])
    path=folder/f"outcomes/{identifier:04d}.json"
    config_sha=digest(cfg)
    if path.exists():
        row=read_json(path)
        if row["config_sha256"]!=config_sha or row["case_id"]!=cid or row["id"]!=identifier:
            raise RuntimeError("Checkpoint/config/ID mismatch")
        if row["status"]!="retained" or row["reached_RF"]>=cfg["horizon_RF"]-1e-7:
            return row
    else:
        state=[float(start[k]) for k in ("lab_x","lab_y","lab_vx_tau","lab_vy_tau")]
        row=dict(case_id=cid,id=identifier,replicate=int(start["replicate"]),seed=int(start["seed"]),
                 config_sha256=config_sha,field_sha256=cfg["field_sha256"],status="retained",
                 reached_RF=0.,first_exit_RF=None,final_state=state,wall_seconds=0.,nfev=0,
                 attempted_steps=0,hidden_exit=False,history=[])
        if np.linalg.norm(state[:2])>=model.aperture_rho:
            row.update(status="initial_exit",first_exit_RF=0.,complete=True)
            atomic_json(path,row)
            return row
    for end in cfg["segment_endpoints_RF"]:
        if end<=row["reached_RF"]+1e-7:
            continue
        tick=time.perf_counter()
        result,stats=compiled_segment(model,row["final_state"],row["reached_RF"],end,
                                     rtol=cfg["rtol"],atol=cfg["atol"],max_step_rf=cfg["max_step_RF"],samples_per_rf=1)
        row.update(status=result.status,reached_RF=result.reached_period,first_exit_RF=result.escape_period,
                   final_state=result.final_state.tolist(),wall_seconds=row["wall_seconds"]+time.perf_counter()-tick,
                   nfev=row["nfev"]+result.nfev,attempted_steps=row["attempted_steps"]+stats["steps"],
                   hidden_exit=row["hidden_exit"] or stats["hidden_exit"])
        row["history"].append(dict(target_RF=end,reached_RF=result.reached_period,status=result.status,first_exit_RF=result.escape_period))
        row["complete"]=result.status!="retained" or result.reached_period>=cfg["horizon_RF"]-1e-7
        atomic_json(path,row)
        if result.status!="retained":
            break
    return row


def terminal(path,horizon):
    if not path.exists():
        return False
    row=read_json(path)
    return row["status"]!="retained" or row["reached_RF"]>=horizon-1e-7


def run_pilot(workers,limit):
    _,cases=load_cases()
    library()
    jobs=[]
    for i in range(256):
        for cid,cfg,model,starts in cases:
            folder=OUT/f"cases/{cid}"
            if not terminal(folder/f"outcomes/{i:04d}.json",cfg["horizon_RF"]):
                jobs.append((folder,cid,cfg,model,starts[i]))
    if limit is not None:
        jobs=jobs[:limit]
    began,cpu=time.perf_counter(),time.process_time()
    finished=0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run_job,*job) for job in jobs]
        for future in as_completed(futures):
            future.result();finished+=1
            if finished%64==0 or finished==len(jobs):
                progress=dict(finished_new=finished,scheduled=len(jobs),elapsed_seconds=time.perf_counter()-began,
                              workers=workers,PID=os.getpid())
                atomic_json(OUT/"progress.json",progress)
                print(json.dumps(progress),flush=True)
    elapsed=time.perf_counter()-began
    try:
        peak=int(subprocess.check_output(["powershell.exe","-NoProfile","-Command",f"(Get-Process -Id {os.getpid()}).PeakWorkingSet64"],
                                        text=True,creationflags=subprocess.CREATE_NO_WINDOW).strip())
    except (OSError,ValueError,subprocess.CalledProcessError):
        peak=None
    receipt=dict(workers=workers,new_jobs=finished,elapsed_wall_seconds=elapsed,process_CPU_seconds=time.process_time()-cpu,
                 peak_working_set_bytes=peak,logical_CPUs=os.cpu_count(),processor=platform.processor(),platform=platform.platform(),
                 sources=check_inputs()["sources"],benchmark_limit=limit)
    number=len(list(OUT.glob("execution_*.json")))+1
    atomic_json(OUT/f"execution_{number:03d}.json",receipt)
    print(json.dumps(receipt,indent=2),flush=True)


def controls():
    preflight,cases=load_cases()
    lookup={cid:(cfg,model,starts) for cid,cfg,model,starts in cases}
    rows=[]
    for cid,cfg,model,starts in cases:
        for identifier in preflight["cap64_ids_per_case"]:
            primary=read_json(OUT/f"cases/{cid}/outcomes/{identifier:04d}.json")
            path=OUT/f"controls/cap64/{cid}_{identifier:04d}.json"
            cfg64=dict(cfg,max_step_RF=1/64)
            if path.exists():
                other=read_json(path)
                if other["config_sha256"]!=digest(cfg64):
                    raise RuntimeError("Cap64 checkpoint differs")
            else:
                temporary=OUT/f"controls/cap64_checkpoints/{cid}"
                other=run_job(temporary,cid,cfg64,model,starts[identifier])
                atomic_json(path,other)
            difference=abs(primary["first_exit_RF"]-other["first_exit_RF"]) if primary["first_exit_RF"] is not None and other["first_exit_RF"] is not None else None
            rows.append(dict(case_id=cid,id=identifier,control="cap64",primary_status=primary["status"],
                             control_status=other["status"],status_match=primary["status"]==other["status"],exit_abs_difference_RF=difference,
                             final_state_max_abs_difference=float(np.max(abs(np.array(primary["final_state"])-other["final_state"])))))
    for job in preflight["independent_references"]:
        cid,identifier=job["case_id"],job["id"]
        cfg,model,starts=lookup[cid]
        path=OUT/f"controls/scipy/{cid}_{identifier:04d}.json"
        if path.exists():
            reference=read_json(path)
        else:
            m=cfg["mode"]
            def rhs(tau,state):
                query=state[:2]
                norm=np.linalg.norm(query)
                if norm>1:
                    query=query/norm
                return np.r_[state[2:],polar_reference_acceleration(m["p"],m["n"],m["beta"],m["g"],query,tau,m["phase_rad"])]
            initial=[float(starts[identifier][k]) for k in ("lab_x","lab_y","lab_vx_tau","lab_vy_tau")]
            tick=time.perf_counter()
            reference=reference_segment(model,initial,0.,1000.,rhs=rhs)
            reference.update(selection=job["selection"],wall_seconds=time.perf_counter()-tick,config_sha256=digest(cfg))
            atomic_json(path,reference)
        if reference.get("config_sha256")!=digest(cfg):
            raise RuntimeError("Independent reference config mismatch")
        primary=read_json(OUT/f"cases/{cid}/outcomes/{identifier:04d}.json")
        difference=abs(primary["first_exit_RF"]-reference["first_exit_RF"]) if primary["first_exit_RF"] is not None and reference["first_exit_RF"] is not None else None
        rows.append(dict(case_id=cid,id=identifier,control="independent_SciPy_DOP853_polar_power_roots",
                         primary_status=primary["status"],control_status=reference["status"],
                         status_match=primary["status"]==reference["status"],exit_abs_difference_RF=difference,
                         final_state_max_abs_difference=float(np.max(abs(np.array(primary["final_state"])-reference["final_state"])))))
        print(json.dumps(dict(reference_completed=len([r for r in rows if r["control"].startswith("independent")]),
                              reference_total=len(preflight["independent_references"]))),flush=True)
    OUT.joinpath("controls").mkdir(exist_ok=True)
    OUT.joinpath("controls/comparisons.csv").write_bytes(csv_data(rows))
    errors=[r for r in rows if not r["status_match"] or r["control_status"]=="numerical_error" or
            (r["exit_abs_difference_RF"] is not None and r["exit_abs_difference_RF"]>1e-5) or
            (r["primary_status"]=="retained" and r["final_state_max_abs_difference"]>1e-6)]
    audit=dict(status="PASS" if not errors else "REVIEW_REQUIRED",comparisons=len(rows),
               cap64_comparisons=sum(r["control"]=="cap64" for r in rows),
               independent_comparisons=sum(r["control"].startswith("independent") for r in rows),
               discrepancies=errors,
               max_exit_difference_RF=max((r["exit_abs_difference_RF"] or 0.) for r in rows),
               max_retained_state_difference=max((r["final_state_max_abs_difference"] for r in rows if r["primary_status"]=="retained"),default=0.),
               limits="diagnostic IDs; not full ensemble convergence; floating-point event validation")
    atomic_json(OUT/"controls/audit.json",audit)
    print(json.dumps(audit,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare",action="store_true")
    mode.add_argument("--run",action="store_true")
    mode.add_argument("--controls",action="store_true")
    mode.add_argument("--check-inputs",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--limit",type=int)
    args=parser.parse_args()
    if args.workers<1 or (args.limit is not None and args.limit<1):
        parser.error("Positive worker/limit counts required")
    if args.prepare:
        prepare()
    elif args.run:
        run_pilot(args.workers,args.limit)
    elif args.controls:
        controls()
    else:
        p=check_inputs();print(json.dumps(dict(status=p["status"],unique_cases=p["unique_cases"],total_points=p["total_points"])))


if __name__=="__main__":
    main()
