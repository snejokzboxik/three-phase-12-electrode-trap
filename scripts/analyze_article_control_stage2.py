"""Measure baseline slow periods, then compare the completed control runs.

Uses actual chirped RF phase in a local trend fit. Window-width, mesh and
step sensitivities are reported separately; none is a continuum error bound.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from scipy.interpolate import CubicSpline

from run_article_control_pilot import sha,write_json,write_csv
from run_article_control_stage2 import OUT
from three_phase_trap.rf_control import RFDrive,ControlledRFModel
from three_phase_trap.control_analysis import phase_aware_trend,radial_turning_diagnostics,leading_radial_period
from run_article_control_pilot import load_base


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_trace(job):
    folder = ROOT/job["folder"]
    config,saved = read(folder/"config.json"),read(folder/"checkpoint.json")
    if not saved["complete"] or saved["status"]!="retained":
        raise ValueError(f"full-horizon retained trajectory required: {folder}")
    times,states = [],[]
    for i,segment in enumerate(saved["segments"]):
        path = folder/segment["file"]
        if sha(path)!=segment["sha256"]:
            raise ValueError("dense trace changed")
        with np.load(path,allow_pickle=False) as data:
            times.append(data["reference_cycles"][int(i>0):]/config["reference_frequency_Hz"])
            states.append(data["states"][int(i>0):])
    return config,np.concatenate(times),np.concatenate(states)


def diagnose(job,expected_period,*,tail_only=False):
    config,t,state = load_trace(job)
    phase = RFDrive(**config["drive"]).phase(t)
    results,trends = {},{}
    for window in (1.,2.):
        trend = phase_aware_trend(t,state[:,:2]*config["length_m"],phase,
                                 centre_stride=config["samples_per_reference_cycle"],half_window_cycles=window)
        # Leave two RF cycles after the ramp for both filter widths.
        start = config["tail_start_s"]+2/min(config["drive"]["frequency_hz"],
                  config["drive"]["final_frequency_hz"] or config["drive"]["frequency_hz"]) if tail_only else None
        diag = radial_turning_diagnostics(trend,expected_period,start_s=start)
        results[str(window)],trends[str(window)] = diag,trend
    primary,wide = results["1.0"],results["2.0"]
    primary = dict(primary)
    primary.update({"window_period_difference_s":abs(primary["full_period_s"]-wide["full_period_s"]),
                    "window_turning_radius_difference_m":abs(primary["mean_turning_radius_m"]-wide["mean_turning_radius_m"]),
                    "window_precession_difference_rad_s":abs(primary["precession_rad_s"]-wide["precession_rad_s"]),
                    "window_micromotion_difference_m":abs(primary["micromotion_rms_at_turning_m"]-wide["micromotion_rms_at_turning_m"])})
    return config,primary,trends["1.0"],results


def baseline():
    index = read(OUT/"baseline_index.json")
    output = {"baseline_index_sha256":sha(OUT/"baseline_index.json"),"periods":{},"checkpoint_sha256":{},
              "method":"twice radial-maxima spacing of phase-aware quadratic trend; half-window 1 RF cycle, checked at 2 cycles",
              "analysis_code_sha256":sha(ROOT/"src/three_phase_trap/control_analysis.py")}
    for job in index["jobs"]:
        scheme = job["config"]["scheme"]
        base,_ = load_base(scheme,50)
        estimate = leading_radial_period(base,.5,{"R":4,"D":6}[scheme],job["config"]["reference_frequency_Hz"])
        config,diag,trend,windows = diagnose(job,estimate)
        if diag["period_relative_std"]>.02 or diag["window_period_difference_s"]>.005*diag["full_period_s"]:
            raise ValueError("baseline is not resolved as a nearly radial periodic orbit")
        output["periods"][scheme] = {**diag,"leading_pseudopotential_period_s":estimate,
                                     "source_folder":job["folder"]}
        output["checkpoint_sha256"][scheme] = sha(ROOT/job["folder"]/"checkpoint.json")
        write_json(ROOT/job["folder"]/"slow_diagnostics.json",{"primary":diag,"windows":windows})
        print(f"{scheme}: T={diag['full_period_s']*1e3:.9g} ms, peaks={diag['radial_maxima_count']}, precession={diag['precession_rad_s']:.9g} rad/s",flush=True)
    output["common_reference_period_s"] = max(d["full_period_s"] for d in output["periods"].values())
    write_json(OUT/"baseline_periods.json",output)


def analyze():
    calibration = read(OUT/"baseline_periods.json")
    rows,lookup,trends,raw_configs = [],{},{},{}
    for stage in ("main","controls"):
        index = read(OUT/f"{stage}_index.json")
        for job in index["jobs"]:
            cfg = job["config"]
            scheme = cfg["scheme"]
            config,diag,trend,windows = diagnose(job,calibration["periods"][scheme]["full_period_s"],tail_only=True)
            key = (scheme,cfg["ramp_factor_common_period"],cfg["protocol"],cfg["mesh_um"],cfg["steps_per_fast_cycle"])
            lookup[key],trends[key],raw_configs[key] = diag,trend,config
            row = {"stage":stage,"scheme":scheme,"ramp_common_periods":cfg["ramp_factor_common_period"],
                   "protocol":cfg["protocol"],"mesh_um":cfg["mesh_um"],"steps":cfg["steps_per_fast_cycle"],
                   "folder":job["folder"],**{k:v for k,v in diag.items() if k!="peak_times_s"}}
            rows.append(row)
            write_json(ROOT/job["folder"]/"slow_diagnostics.json",{"primary":diag,"windows":windows})
    write_csv(OUT/"slow_summary.csv",rows)
    contrasts = []
    for row in rows:
        if row["stage"]!="main":
            continue
        scheme,k,protocol = row["scheme"],row["ramp_common_periods"],row["protocol"]
        ref = lookup[(scheme,k,"constant",50,64)]
        power = {"R":4,"D":6}[scheme]
        prediction = {"constant":1.,"amplitude_down":.8**(-1/power),"chirp_down":.8**(1/power),"compensated_down":1.}[protocol]
        period_prediction = {"constant":1.,"amplitude_down":.8**(-2/power),"chirp_down":.8**(2/power),"compensated_down":1.}[protocol]
        micro_prediction = {"constant":1.,"amplitude_down":.8**(1/power),"chirp_down":.8**(-1-1/power),"compensated_down":1.25}[protocol]
        contrasts.append({"scheme":scheme,"ramp_common_periods":k,"protocol":protocol,
                          "radius_ratio":row["mean_turning_radius_m"]/ref["mean_turning_radius_m"],
                          "adiabatic_radial_radius_ratio_prediction":prediction,
                          "period_ratio":row["full_period_s"]/ref["full_period_s"],
                          "adiabatic_radial_period_ratio_prediction":period_prediction,
                          "precession_delta_rad_s":row["precession_rad_s"]-ref["precession_rad_s"],
                          "micromotion_turning_ratio":row["micromotion_rms_at_turning_m"]/ref["micromotion_rms_at_turning_m"],
                          "adiabatic_radial_micromotion_turning_ratio_prediction":micro_prediction,
                          "radius_difference_um":(row["mean_turning_radius_m"]-ref["mean_turning_radius_m"])*1e6})
    write_csv(OUT/"protocol_contrasts.csv",contrasts)
    controls = []
    for scheme in ("R","D"):
        nominal = (scheme,5.,"compensated_down",50,64)
        for name,other in (("time_step",(scheme,5.,"compensated_down",50,128)),
                           ("field_mesh",(scheme,5.,"compensated_down",35,64))):
            a,b = lookup[nominal],lookup[other]
            controls.append({"scheme":scheme,"control":name,
                             "turning_radius_difference_um":abs(a["mean_turning_radius_m"]-b["mean_turning_radius_m"])*1e6,
                             "period_difference_s":abs(a["full_period_s"]-b["full_period_s"]),
                             "precession_difference_rad_s":abs(a["precession_rad_s"]-b["precession_rad_s"]),
                             "micromotion_turning_difference_um":abs(a["micromotion_rms_at_turning_m"]-b["micromotion_rms_at_turning_m"])*1e6})
    write_csv(OUT/"numerical_controls.csv",controls)
    paired_controls = []
    for scheme in ("R","D"):
        def contrast(mesh,steps):
            comp = lookup[(scheme,5.,"compensated_down",mesh,steps)]
            const = lookup[(scheme,5.,"constant",mesh,steps)]
            return {"radius_ratio":comp["mean_turning_radius_m"]/const["mean_turning_radius_m"],
                    "precession_delta_rad_s":comp["precession_rad_s"]-const["precession_rad_s"],
                    "micromotion_ratio":comp["micromotion_rms_at_turning_m"]/const["micromotion_rms_at_turning_m"]}
        reference = contrast(50,64)
        for label,mesh,steps in (("time_step",50,128),("field_mesh",35,64)):
            alternative = contrast(mesh,steps)
            paired_controls.append({"scheme":scheme,"control":label,
                                    **{f"absolute_change_{key}":abs(reference[key]-alternative[key]) for key in reference}})
    write_csv(OUT/"paired_numerical_controls.csv",paired_controls)
    # A stationary inverse map is used only in the final constant hold.
    # It checks the filter, not the derivative corrections inside the chirp.
    inverse_checks = []
    from run_acceptance_v12 import _load_q,MASS,E_CHARGE,OMEGA,LENGTH
    from three_phase_trap.rf_reconstruction import HarmonicQuadratures
    from three_phase_trap.micromotion import recover_slow_state
    for job in read(OUT/"main_index.json")["jobs"]:
        cfg = job["config"]
        if cfg["ramp_factor_common_period"]!=5. or cfg["protocol"] not in ("constant","compensated_down"):
            continue
        config,t,full = load_trace(job)
        key = (cfg["scheme"],5.,cfg["protocol"],50,64)
        trend = trends[key]
        q,_ = _load_q(50,{"R":"A","D":"C"}[cfg["scheme"]])
        drive = RFDrive(**cfg["drive"])
        times = trend["time_s"]
        mask = times>=cfg["tail_start_s"]+4/drive.end_frequency_hz
        times = times[mask]
        values = CubicSpline(t,full,axis=0)(times)*np.array([LENGTH,LENGTH,LENGTH*OMEGA,LENGTH*OMEGA])
        field = HarmonicQuadratures(q.cosine*drive.amplitude(times[-1]),q.sine*drive.amplitude(times[-1]),q.reference_radius)
        inverse = recover_slow_state(field,values,E_CHARGE,MASS,2*np.pi*drive.end_frequency_hz,drive.phase(times))
        difference = np.linalg.norm(inverse[:,:2]-trend["position_m"][mask],axis=1)
        inverse_diag = radial_turning_diagnostics(
            {"time_s":times,"position_m":inverse[:,:2],"micromotion_rms_m":np.zeros(len(times))},
            calibration["periods"][cfg["scheme"]]["full_period_s"])
        filtered_diag = lookup[key]
        inverse_checks.append({"scheme":cfg["scheme"],"protocol":cfg["protocol"],
                               "position_vector_RMS_um":float(np.sqrt(np.mean(difference**2))*1e6),
                               "position_max_um":float(difference.max()*1e6),
                               "inverse_precession_rad_s":inverse_diag["precession_rad_s"],
                               "phase_filter_precession_rad_s":filtered_diag["precession_rad_s"],
                               "inverse_turning_radius_m":inverse_diag["mean_turning_radius_m"],
                               "phase_filter_turning_radius_m":filtered_diag["mean_turning_radius_m"],
                               "scope":"leading inverse at final fixed parameters; difference includes transform truncation"})
    write_csv(OUT/"inverse_filter_comparison.csv",inverse_checks)
    potential_checks = []
    angles = np.arange(12)*2*np.pi/12+.137
    points = np.concatenate([radius*np.column_stack((np.cos(angles),np.sin(angles)))
                             for radius in (.125,.5,.875)])
    for key,cfg in raw_configs.items():
        scheme,factor,protocol,mesh,steps = key
        if factor!=5. or mesh!=50 or steps!=64:
            continue
        base,_ = load_base(scheme,50)
        controlled = ControlledRFModel(base,RFDrive(**cfg["drive"]),cfg["reference_frequency_Hz"],250.)
        initial = np.array([controlled.pseudopotential(point,0.) for point in points])
        anchor_initial = controlled.pseudopotential([.5,0.],0.)
        for fraction in (0.,.5,1.):
            time = cfg["ramp_start_s"]+fraction*cfg["ramp_duration_s"]
            tau = 2*np.pi*cfg["reference_frequency_Hz"]*time
            actual = np.array([controlled.pseudopotential(point,tau) for point in points])
            anchor = controlled.pseudopotential([.5,0.],tau)
            expected_scale = (controlled.drive.amplitude(time)/250.*cfg["reference_frequency_Hz"]/controlled.drive.frequency(time))**2
            potential_checks.append({"scheme":scheme,"protocol":protocol,"ramp_fraction":fraction,
                    "frozen_energy_scale_ratio":float(expected_scale),
                    "max_relative_error_vs_global_scaling":float(np.max(abs(actual/initial-expected_scale))),
                    "max_relative_normalized_shape_change":float(np.max(abs((actual/anchor)/(initial/anchor_initial)-1))),
                    "scope":"frozen leading pseudopotential on 36 spatial points; not an exact dynamic potential"})
    write_csv(OUT/"frozen_pseudopotential_check.csv",potential_checks)
    plot_results(contrasts,trends,raw_configs)
    plot_fine_dynamics(lookup)
    write_json(OUT/"analysis_completion.json",{"main_cases":sum(r["stage"]=="main" for r in rows),
               "control_cases":sum(r["stage"]=="controls" for r in rows),
               "common_period_s":calibration["common_reference_period_s"],
               "analysis_sha256":sha(Path(__file__)),"filter_sha256":sha(ROOT/"src/three_phase_trap/control_analysis.py"),
               "source_indices_sha256":{name:sha(OUT/f"{name}_index.json") for name in ("baseline","main","controls")},
               "scope":"one matched slow launch; finite horizons; full N48 fields, not native P4 force"})
    for r in contrasts:
        if r["ramp_common_periods"]==5.:
            print(f"{r['scheme']} {r['protocol']}: radius ratio={r['radius_ratio']:.8f}, micro ratio={r['micromotion_turning_ratio']:.6f}, precession delta={r['precession_delta_rad_s']:.6g} rad/s",flush=True)


def plot_results(contrasts,trends,configs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
    calibration = read(OUT/"baseline_periods.json")
    for i,scheme in enumerate(("R","D")):
        cfg = configs[(scheme,5.,"constant",50,64)]
        for protocol in ("constant","amplitude_down","chirp_down","compensated_down"):
            trend = trends[(scheme,5.,protocol,50,64)]
            turning = radial_turning_diagnostics(trend,calibration["periods"][scheme]["full_period_s"])
            peak_times = np.asarray(turning["peak_times_s"])
            radii = np.linalg.norm(CubicSpline(trend["time_s"],trend["position_m"],axis=0)(peak_times),axis=1)
            axes[i,0].plot(peak_times*1e3,radii*1e3,".-",label=protocol,lw=.8,ms=3)
        axes[i,0].axvspan(cfg["ramp_start_s"]*1e3,cfg["tail_start_s"]*1e3,color="grey",alpha=.12)
        axes[i,0].set(xlabel="Time (ms)",ylabel=f"{scheme}: slow turning radius (mm)")
        subset=[r for r in contrasts if r["scheme"]==scheme and r["ramp_common_periods"]==5.]
        names=[r["protocol"] for r in subset]
        axes[i,1].plot(range(len(names)),[r["radius_ratio"] for r in subset],"o",label="RF trajectories")
        axes[i,1].plot(range(len(names)),[r["adiabatic_radial_radius_ratio_prediction"] for r in subset],"x",label="Radial action prediction")
        axes[i,1].set_xticks(range(len(names)),[n.replace("_down","") for n in names],rotation=15)
        axes[i,1].set(ylabel=f"{scheme}: turning amplitude / constant")
        axes[i,0].legend(fontsize=8)
        axes[i,1].legend(fontsize=8)
        for ax in axes[i]:
            ax.grid(alpha=.2)
    fig.savefig(OUT/"matched_control_results.png",dpi=180)
    fig.savefig(OUT/"matched_control_results.pdf")
    plt.close(fig)


def plot_fine_dynamics(lookup):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,2,figsize=(10,6),layout="constrained")
    for col,scheme in enumerate(("R","D")):
        for mesh,steps,marker,label in ((50,64,"o","h50, 64 steps/RF"),
                                       (35,64,"^","h35, 64 steps/RF"),
                                       (50,128,"x","h50, 128 steps/RF")):
            data = [lookup[(scheme,5.,p,mesh,steps)] for p in ("constant","compensated_down")]
            axes[0,col].errorbar([0,1],[d["micromotion_rms_at_turning_m"]*1e6 for d in data],
                     yerr=[d["window_micromotion_difference_m"]*1e6 for d in data],
                     fmt=marker+"-",label=label,ms=6,lw=.8,capsize=3)
            axes[1,col].errorbar([0,1],[d["precession_rad_s"] for d in data],
                     yerr=[d["window_precession_difference_rad_s"] for d in data],
                     fmt=marker+"-",label=label,ms=6,lw=.8,capsize=3)
        axes[0,col].set(title=f"{scheme}: compensated frequency change",ylabel="RF RMS at radial turns (um)")
        axes[1,col].set(ylabel="Local line-angle slope (rad/s)")
        for ax in axes[:,col]:
            ax.set_xticks([0,1],["100 kHz, 250 V","80 kHz, 200 V"])
            ax.set_xlim(-.15,1.15)
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8)
    fig.savefig(OUT/"compensated_fine_dynamics.png",dpi=180)
    fig.savefig(OUT/"compensated_fine_dynamics.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("baseline","results"),required=True)
    args = parser.parse_args()
    baseline() if args.stage=="baseline" else analyze()


if __name__=="__main__":
    main()
