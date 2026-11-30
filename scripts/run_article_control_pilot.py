"""Audit existing V12 runs and run a small, resumable pure R/D control pilot.

No production queue is started. The 100-reference-cycle default is a solver
and protocol pilot, not an adiabaticity, precession or acceptance measurement.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import scipy

from run_acceptance_v12 import _load_q, MASS, E_CHARGE, FREQUENCY, OMEGA, LENGTH
from three_phase_trap.dimensionless_dynamics_v12 import DimensionlessRFModel, integrate_segment
from three_phase_trap.rf_control import RFDrive, ControlledRFModel, integrate_control_segment

OUT = ROOT / "outputs/article_control_study/v1"
PROTOCOLS = ("constant", "amplitude_down", "chirp_down", "compensated_down")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError("refusing an empty CSV")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def audit_inputs():
    """Count saved checkpoints, independently of old progress summaries."""
    home = ROOT / "outputs/octupole_comparison_home/dimensionless_acceptance_v12"
    runs = []
    selected = ("*equal_broad_lambda*", "*matched_ref4mm*", "*phase_average_pilot*")
    folders = sorted({p for pattern in selected for p in (home/"runs").glob(pattern)})
    for folder in folders:
        config = json.loads((folder/"config.json").read_text(encoding="utf-8"))
        counts, by_model = Counter(), {}
        for path in sorted((folder/"checkpoints").rglob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if data.get("config_hash") != config["config_hash"]:
                    counts["config_mismatch"] += 1
                    continue
                state = np.asarray(data.get("state_dimensionless"), dtype=float)
                reached = float(data["reached_RF"])
                if state.shape != (4,) or not np.all(np.isfinite(state)) or not math.isfinite(reached):
                    counts["invalid_state"] += 1
                    continue
                status = data["status"]
                if data.get("complete") is True and status in ("retained", "escaped"):
                    if reached < 0 or reached > config["horizon_RF"] + 1e-8:
                        counts["invalid_horizon"] += 1
                        continue
                    if status == "retained" and not math.isclose(reached,config["horizon_RF"],abs_tol=1e-8):
                        counts["invalid_horizon"] += 1
                        continue
                    if status == "escaped" and (data.get("escape_RF") is None or
                            not math.isclose(float(data["escape_RF"]),reached,abs_tol=1e-8)):
                        counts["invalid_exit"] += 1
                        continue
                    counts[status] += 1
                    by_model.setdefault(data["model"], Counter())[status] += 1
                elif status == "retained" and data.get("complete") is False:
                    counts["partial"] += 1
                elif status == "numerical_error":
                    counts["numerical_error"] += 1
                else:
                    counts["invalid_status"] += 1
            except (OSError, ValueError, TypeError, KeyError):
                counts["malformed"] += 1
        planned = (2**config["sample_power"]*config["replicates"]*len(config["models"])
                   *len(config["meshes_um"])*len(config["scales"]))
        runs.append({"path": folder.relative_to(ROOT).as_posix(),
                     "config_hash": config["config_hash"], "planned": planned,
                     "terminal": counts["retained"]+counts["escaped"],
                     "counts": dict(counts), "terminal_by_model": by_model,
                     "config_sha256": sha(folder/"config.json")})
    estimates = home/"results/baseline_equal_250V_phase0_N1000/acceptance_estimates.csv"
    with estimates.open(encoding="utf-8",newline="") as stream:
        baseline = list(csv.DictReader(stream))
    return {"audited_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "saved files only; no assertion about running processes or missing local-only checkpoints",
            "runs": runs, "baseline_estimates_source": estimates.relative_to(ROOT).as_posix(),
            "baseline_estimates_sha256": sha(estimates), "baseline_estimates": baseline}


def load_base(scheme, mesh):
    quadratures, source = _load_q(mesh, {"R":"A", "D":"C"}[scheme])
    model = DimensionlessRFModel.from_physical(
        quadratures.cosine, quadratures.sine, charge_c=E_CHARGE, mass_kg=MASS,
        voltage_v=250., omega_rad_s=OMEGA, length_m=LENGTH,
        reference_radius_m=quadratures.reference_radius, aperture_m=LENGTH,
        name=f"{scheme}_h{mesh}_N48",
    )
    return model, source


def make_drive(protocol, horizon):
    return RFDrive(
        FREQUENCY, 250.,
        final_frequency_hz=.8*FREQUENCY if protocol in ("chirp_down","compensated_down") else None,
        ramp_start_s=.2*horizon/FREQUENCY, ramp_duration_s=.6*horizon/FREQUENCY,
        final_amplitude_ratio=.8 if protocol == "amplitude_down" else 1.,
        voltage_frequency_power=1 if protocol == "compensated_down" else 0,
    )


def trace_point(model, period, state, status):
    t = period/FREQUENCY
    return {"reference_cycles": float(period), "time_s": t,
            "drive_cycles": float((model.drive.phase(t)-model.drive.phase(0))/(2*np.pi)),
            "frequency_Hz": float(model.drive.frequency(t)), "voltage_V": float(model.drive.amplitude(t)),
            "rho_x":float(state[0]),"rho_y":float(state[1]),"u_x":float(state[2]),"u_y":float(state[3]),
            "radius_m": float(np.linalg.norm(state[:2])*LENGTH), "status":status}


def run_case(folder, key, model, initial, horizon, steps, config_hash):
    checkpoint = folder/"checkpoints"/f"{key}.json"
    started = time.perf_counter()
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        if saved["config_hash"] != config_hash:
            raise ValueError("checkpoint configuration mismatch")
    else:
        saved = {"config_hash":config_hash, "status":"retained", "complete":False,
                 "reached_reference_cycles":0.,"state":initial.tolist(), "nfev":0,
                 "sampled_max_radius_rho":float(np.linalg.norm(initial[:2])),
                 "wall_s":0., "trace":[trace_point(model,0.,initial,"retained")]}
    while not saved["complete"]:
        start = saved["reached_reference_cycles"]
        end = min(horizon, start + 5.)
        result = integrate_control_segment(model,saved["state"],start,end,
                                           steps_per_fast_cycle=steps,samples_per_reference_cycle=8)
        saved.update(status=result.status, state=result.final_state.tolist(),
                     reached_reference_cycles=result.reached_period,
                     sampled_max_radius_rho=max(saved["sampled_max_radius_rho"],result.max_radius_sampled_rho),
                     nfev=saved["nfev"]+result.nfev, message=result.message)
        saved["trace"].append(trace_point(model,result.reached_period,result.final_state,result.status))
        saved["complete"] = result.status != "retained" or result.reached_period >= horizon-1e-10
        saved["wall_s"] += time.perf_counter()-started
        started = time.perf_counter()
        write_json(checkpoint,saved)
    write_csv(folder/"traces"/f"{key}.csv",saved["trace"])
    final = saved["trace"][-1]
    row = {"case":key,"status":saved["status"],"reached_reference_cycles":saved["reached_reference_cycles"],
           "drive_cycles":final["drive_cycles"],"sampled_max_radius_m":saved["sampled_max_radius_rho"]*LENGTH,
           "final_radius_m":final["radius_m"],"final_frequency_Hz":final["frequency_Hz"],
           "final_voltage_V":final["voltage_V"],"nfev":saved["nfev"],"wall_s":saved["wall_s"],
           "rho_x":final["rho_x"],"rho_y":final["rho_y"],"u_x":final["u_x"],"u_y":final["u_y"]}
    print(f"{key}: {row['status']}, reached={row['reached_reference_cycles']:.3f}, wall={row['wall_s']:.2f}s",flush=True)
    return row


def write_figure(folder, horizon):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.linspace(0,horizon/FREQUENCY,501)
    fig, axes = plt.subplots(1,3,figsize=(12,3.5),layout="constrained")
    for protocol in PROTOCOLS:
        drive = make_drive(protocol,horizon)
        f = drive.frequency(t)/FREQUENCY
        a = drive.amplitude(t)/250.
        for ax, y in zip(axes,(f,a,(a/f)**2)):
            ax.plot(t*1e3,y,label=protocol)
    for ax,label in zip(axes,("Carrier f / f0","Amplitude U / U0","Frozen pseudopotential W / W0")):
        ax.set(xlabel="Time (ms)",ylabel=label)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(folder/"control_protocols.png",dpi=180)
    fig.savefig(folder/"control_protocols.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only",action="store_true")
    parser.add_argument("--horizon",type=float,default=100.)
    parser.add_argument("--meshes",default="50")
    parser.add_argument("--protocols",default=",".join(PROTOCOLS))
    parser.add_argument("--steps",type=int,default=64)
    args = parser.parse_args()
    if not math.isfinite(args.horizon) or args.horizon <= 0 or args.steps < 16:
        parser.error("horizon must be positive and finite; steps >= 16")
    meshes = [int(x) for x in args.meshes.split(",")]
    protocols = args.protocols.split(",")
    if any(x not in (35,50) for x in meshes) or any(x not in PROTOCOLS for x in protocols):
        parser.error("meshes are 35/50; select known protocols")
    if len(set(meshes)) != len(meshes) or len(set(protocols)) != len(protocols):
        parser.error("duplicate meshes/protocols are not allowed")
    audit = audit_inputs()
    write_json(OUT/"input_audit.json",audit)
    if args.audit_only:
        print(json.dumps([{k:r[k] for k in ("path","planned","terminal","counts")} for r in audit["runs"]],indent=2))
        return
    angle = np.deg2rad(22.5)
    initial = np.array([.5*np.cos(angle),.5*np.sin(angle),0.,0.])
    bases = {(scheme,mesh):load_base(scheme,mesh) for scheme in ("R","D") for mesh in meshes}
    config = {"purpose":"finite-duration implementation pilot, not an acceptance or adiabaticity result",
              "format_version":1,"meshes_um":meshes,"protocols":protocols,
              "horizon_reference_cycles":args.horizon,"steps_per_fast_cycle":args.steps,
              "rtol":2e-10,"atol":2e-12,"reference_frequency_Hz":FREQUENCY,
              "reference_voltage_V":250.,"mass_kg":MASS,"charge_C":E_CHARGE,"length_m":LENGTH,
              "initial_state_fixed_reference_units":initial.tolist(),"initial_RF_phase_rad":0.,
              "drives":{p:asdict(make_drive(p,args.horizon)) for p in protocols},
              "fields":{f"{s}_h{m}":{"path":path.relative_to(ROOT).as_posix(),"sha256":sha(path)}
                        for (s,m),(_,path) in bases.items()},
              "code_sha256":{p:sha(ROOT/p) for p in (
                  "scripts/run_article_control_pilot.py","src/three_phase_trap/rf_control.py",
                  "src/three_phase_trap/dimensionless_dynamics_v12.py")}}
    key = hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16]
    folder = OUT/"pilot"/key
    write_json(folder/"config.json",config)
    write_json(folder/"input_audit.json",audit)
    rows, legacy_checks = [], []
    for (scheme,mesh),(base,_) in bases.items():
        for protocol in protocols:
            model = ControlledRFModel(base,make_drive(protocol,args.horizon),FREQUENCY,250.)
            rows.append(run_case(folder,f"{scheme}_h{mesh}_{protocol}",model,initial,args.horizon,args.steps,key))
        model = ControlledRFModel(base,RFDrive(FREQUENCY,250.),FREQUENCY,250.)
        old = integrate_segment(base,initial,0.,2.)
        new = integrate_control_segment(model,initial,0.,2.)
        error = float(np.max(abs(old.final_state-new.final_state)))
        legacy_checks.append({"scheme":scheme,"mesh_um":mesh,"max_state_difference":error,
                              "statuses_agree":old.status==new.status})
    write_csv(folder/"summary.csv",rows)
    write_json(folder/"legacy_checks.json",legacy_checks)
    write_json(folder/"environment.json",{"python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__,
                "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()})
    write_figure(folder,args.horizon)
    errors = [r for r in rows if r["status"]=="numerical_error"]
    legacy_ok = all(r["statuses_agree"] and r["max_state_difference"]<1e-10 for r in legacy_checks)
    write_json(folder/"completion.json",{"all_cases_terminal":not errors,"legacy_constant_limit_passed":legacy_ok,
                "cases":len(rows),"numerical_errors":len(errors),"config_hash":key})
    print(folder.relative_to(ROOT).as_posix(),flush=True)
    if errors or not legacy_ok:
        raise SystemExit("pilot has unresolved integration or constant-limit errors")


if __name__ == "__main__":
    main()
