"""Matched starts and slow-period-based control study for pure R/D fields.

Stages: baseline (measure periods first), main (four protocols, two ramp
durations), controls (mesh/step checks of the longest compensated ramp).
All jobs checkpoint every 100 reference cycles. No V12 acceptance queue runs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np

from run_acceptance_v12 import _load_q, MASS, E_CHARGE, FREQUENCY, OMEGA, LENGTH
from run_article_control_pilot import load_base, sha, write_json
from three_phase_trap.rf_control import RFDrive, ControlledRFModel, integrate_control_trace_segment
from three_phase_trap.rf_reconstruction import HarmonicQuadratures
from three_phase_trap.micromotion import matched_full_state, recover_slow_state
from three_phase_trap.control_analysis import leading_radial_period

OUT = ROOT/"outputs/article_control_study/v2"
PROTOCOLS = ("constant","amplitude_down","chirp_down","compensated_down")
RAMP_FACTORS = (1.,5.)


def prepared_job(scheme,mesh,steps,protocol,*,horizon_s,ramp_start_s,ramp_duration_s,ramp_factor=None):
    base,source = load_base(scheme,mesh)
    q,_ = _load_q(mesh,{"R":"A","D":"C"}[scheme])
    field = HarmonicQuadratures(250*q.cosine,250*q.sine,q.reference_radius)
    angle = np.deg2rad(22.5)
    position = .004*np.array([np.cos(angle),np.sin(angle)])
    velocity = np.zeros(2)
    full = matched_full_state(field,position,velocity,E_CHARGE,MASS,OMEGA,0.)
    slow = recover_slow_state(field,full,E_CHARGE,MASS,OMEGA,0.)
    units = np.array([LENGTH,LENGTH,LENGTH*OMEGA,LENGTH*OMEGA])
    drive = RFDrive(FREQUENCY,250.,final_frequency_hz=.8*FREQUENCY if protocol in ("chirp_down","compensated_down") else None,
                    ramp_start_s=ramp_start_s,ramp_duration_s=ramp_duration_s,
                    final_amplitude_ratio=.8 if protocol=="amplitude_down" else 1.,
                    voltage_frequency_power=1 if protocol=="compensated_down" else 0)
    config = {"study":"matched pure R/D control, one slow launch, not ensemble acceptance",
              "scheme":scheme,"mesh_um":mesh,"steps_per_fast_cycle":steps,"protocol":protocol,
              "ramp_factor_common_period":ramp_factor,"horizon_s":horizon_s,
              "ramp_start_s":ramp_start_s,"ramp_duration_s":ramp_duration_s,
              "tail_start_s":ramp_start_s+ramp_duration_s,"drive":asdict(drive),
              "reference_frequency_Hz":FREQUENCY,"voltage_reference_V":250.,
              "mass_kg":MASS,"charge_C":E_CHARGE,"length_m":LENGTH,
              "slow_initial_position_m":position.tolist(),"slow_initial_velocity_m_s":velocity.tolist(),
              "matched_initial_full_SI":full.tolist(),"matched_initial_fixed_reference":(full/units).tolist(),
              "leading_matching_inverse_position_residual_m":float(np.linalg.norm(slow[:2]-position)),
              "leading_matching_inverse_velocity_residual_m_s":float(np.linalg.norm(slow[2:]-velocity)),
              "matching_scope":"leading near-identity transform; not exact slow/full separation",
              "field_path":source.relative_to(ROOT).as_posix(),"field_sha256":sha(source),
              "rtol":2e-10,"atol":2e-12,"samples_per_reference_cycle":32,"segment_reference_cycles":100,
              "code_sha256":{p:sha(ROOT/p) for p in ("src/three_phase_trap/rf_control.py",
                    "src/three_phase_trap/dimensionless_dynamics_v12.py","src/three_phase_trap/micromotion.py",
                    "scripts/run_article_control_stage2.py")}}
    key = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    return {"key":key,"config":config,"folder":(OUT/"runs"/key).relative_to(ROOT).as_posix()}


def execute_job(job):
    config,key = job["config"],job["key"]
    folder = ROOT/job["folder"]
    folder.mkdir(parents=True,exist_ok=True)
    config_path = folder/"config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("immutable run configuration mismatch")
    write_json(config_path,config)
    base,source = load_base(config["scheme"],config["mesh_um"])
    if sha(source)!=config["field_sha256"]:
        raise ValueError("field changed since launch was defined")
    model = ControlledRFModel(base,RFDrive(**config["drive"]),FREQUENCY,250.)
    checkpoint = folder/"checkpoint.json"
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved["config_hash"]!=key:
            raise ValueError("checkpoint fingerprint mismatch")
        for segment in saved["segments"]:
            if sha(folder/segment["file"]) != segment["sha256"]:
                raise ValueError("saved dense segment is missing or changed")
    else:
        saved = {"config_hash":key,"state":config["matched_initial_fixed_reference"],
                 "reached_reference_cycles":0.,"status":"retained","complete":False,
                 "nfev":0,"wall_s":0.,"segments":[],"sampled_max_radius_rho":0.}
    horizon = config["horizon_s"]*FREQUENCY
    while not saved["complete"]:
        start = saved["reached_reference_cycles"]
        stop = min(horizon,start+config["segment_reference_cycles"])
        clock = time.perf_counter()
        result = integrate_control_trace_segment(
            model,saved["state"],start,stop,steps_per_fast_cycle=config["steps_per_fast_cycle"],
            samples_per_reference_cycle=config["samples_per_reference_cycle"],rtol=config["rtol"],atol=config["atol"])
        number = len(saved["segments"])
        relative = f"segments/{number:05d}.npz"
        path = folder/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary = path.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream,reference_cycles=result.reference_cycles,states=result.states)
        temporary.replace(path)
        saved["segments"].append({"file":relative,"sha256":sha(path),
                                  "start_reference_cycles":start,"end_reference_cycles":float(result.reference_cycles[-1])})
        saved.update(state=result.states[-1].tolist(),reached_reference_cycles=float(result.reference_cycles[-1]),
                     status=result.status,nfev=saved["nfev"]+result.nfev,
                     wall_s=saved["wall_s"]+time.perf_counter()-clock,
                     sampled_max_radius_rho=max(saved["sampled_max_radius_rho"],result.sampled_max_radius_rho))
        saved["complete"] = result.status=="escaped" or saved["reached_reference_cycles"]>=horizon-1e-9
        write_json(checkpoint,saved)
        if number%5==0 or saved["complete"]:
            print(f"{config['scheme']} h{config['mesh_um']} s{config['steps_per_fast_cycle']} {config['protocol']} k={config['ramp_factor_common_period']}: {saved['reached_reference_cycles']:.1f}/{horizon:.1f} RF, {saved['status']}",flush=True)
    return {"folder":job["folder"],"key":key,"scheme":config["scheme"],"mesh_um":config["mesh_um"],
            "protocol":config["protocol"],"steps":config["steps_per_fast_cycle"],
            "ramp_factor":config["ramp_factor_common_period"],"status":saved["status"],"wall_s":saved["wall_s"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("baseline","main","controls"),required=True)
    parser.add_argument("--workers",type=int,default=2)
    args = parser.parse_args()
    if args.workers<1 or args.workers>4:
        parser.error("workers must be between 1 and 4")
    jobs = []
    if args.stage=="baseline":
        for scheme in ("R","D"):
            base,_ = load_base(scheme,50)
            estimate = leading_radial_period(base,.5,{"R":4,"D":6}[scheme],FREQUENCY)
            horizon = math.ceil(4.25*estimate*FREQUENCY)/FREQUENCY
            jobs.append(prepared_job(scheme,50,64,"constant",horizon_s=horizon,
                                     ramp_start_s=horizon,ramp_duration_s=estimate))
    else:
        calibration = json.loads((OUT/"baseline_periods.json").read_text(encoding="utf-8"))
        # Freeze the exact measured periods and source hashes before launching.
        baseline_index = json.loads((OUT/"baseline_index.json").read_text(encoding="utf-8"))
        if sha(OUT/"baseline_index.json") != calibration["baseline_index_sha256"]:
            raise ValueError("period calibration no longer matches baseline index")
        for row in baseline_index["jobs"]:
            if sha(ROOT/row["folder"]/"checkpoint.json") != calibration["checkpoint_sha256"][row["config"]["scheme"]]:
                raise ValueError("calibration checkpoint changed")
        common = max(row["full_period_s"] for row in calibration["periods"].values())
        for factor in RAMP_FACTORS if args.stage=="main" else (max(RAMP_FACTORS),):
            for scheme in ("R","D"):
                settings = ([(50,64,p) for p in PROTOCOLS] if args.stage=="main" else
                            [(mesh,steps,p) for mesh,steps in ((35,64),(50,128))
                             for p in ("constant","compensated_down")])
                for mesh,steps,protocol in settings:
                    jobs.append(prepared_job(scheme,mesh,steps,protocol,horizon_s=(3+factor)*common,
                                             ramp_start_s=common,ramp_duration_s=factor*common,ramp_factor=factor))
    index = {"stage":args.stage,"jobs":jobs,"sampling":"one shared slow state; no ensemble claim",
             "main_ramp_factors":RAMP_FACTORS}
    index_path = OUT/f"{args.stage}_index.json"
    if index_path.exists():
        previous = json.loads(index_path.read_text(encoding="utf-8"))
        if previous!=json.loads(json.dumps(index)):
            # Reuse completed mechanics after orchestration-only fixes. Every
            # physical/solver field and the actual RHS/matching code must agree.
            def mechanics(config):
                result = json.loads(json.dumps(config))
                result["code_sha256"].pop("scripts/run_article_control_stage2.py",None)
                return result
            if (len(previous["jobs"])!=len(jobs) or any(mechanics(a["config"])!=mechanics(b["config"])
                    for a,b in zip(previous["jobs"],jobs))):
                raise ValueError("stage index has different mechanics; use a new version")
            jobs = previous["jobs"]
            write_json(OUT/f"{args.stage}_orchestration_reuse.json",{
                "current_script_sha256":sha(Path(__file__)),
                "scope":"saved config, solver/RHS and matching code unchanged; stage index preserved"})
    else:
        write_json(index_path,index)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute_job,job) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())
    write_json(OUT/f"{args.stage}_completion.json",{"all_jobs_completed":len(results)==len(jobs),"results":results})
    print(f"Stage {args.stage}: {len(results)}/{len(jobs)} complete",flush=True)


if __name__=="__main__":
    main()
