"""Out-of-transition prediction using unfitted slow force coefficients."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json,os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from run_article_control_stage4 import ROOT,OUT,field,verify_sources
from run_article_control_pilot import sha,write_json,write_csv
from analyze_article_control_stage2 import read,load_trace
from three_phase_trap.chirped_effective import CompensatedSchedule,ChirpedAveragedModel,integrate_chirped_averaged
from three_phase_trap.chirped_effective_fast import CachedChirpedModel
from three_phase_trap.control_analysis import phase_aware_trend,radial_turning_diagnostics

MODES={"B":"pseudo","F":"frozen","I":"inductive"}


def interval(cfg):
    T=cfg["reference_period_s"]
    start=17*T if cfg["protocol"].startswith("constant") else cfg["tail_start_s"]
    fmin=min([cfg["drive"]["initial_frequency_hz"]]+[leg[2] for leg in cfg["drive"]["legs"]])
    return start+4/fmin,cfg["horizon_s"]-4/fmin


def diagnostic(time,positions,period,start,end):
    return radial_turning_diagnostics({"time_s":time,"position_m":positions,"micromotion_rms_m":np.zeros(len(time))},
                                      period,start_s=start,end_s=end)


def normalized_rms(a,b):
    return float(np.sqrt(np.mean(np.sum((a-b)**2,axis=1)))/.004*100)


def turning_axis(time,position,period):
    diag=diagnostic(time,position,period,None,None)
    peaks=np.asarray(diag["peak_times_s"])
    xy=CubicSpline(time,position,axis=0)(peaks)
    angle=np.unwrap(2*np.arctan2(xy[:,1],xy[:,0]))/2
    return peaks,angle


def run_job(job):
    cfg=job["config"];folder=ROOT/job["folder"]
    archived_runner=verify_sources(cfg)
    if sha(ROOT/cfg["source_field"])!=cfg["source_sha256"]:
        raise ValueError("field changed")
    _,t,full=load_trace(job)
    drive=CompensatedSchedule(**cfg["drive"])
    q,_=field(cfg["variant"],cfg["mesh_um"])
    T=cfg["reference_period_s"]
    start,end=interval(cfg)
    windows,rows,canonical=[],[],[]
    for width in (1.,2.):
        trend=phase_aware_trend(t,full[:,:2]*cfg["length_m"],drive.phase(t),centre_stride=32,half_window_cycles=width)
        times,xy,velocity=trend["time_s"],trend["position_m"],trend["velocity_m_s"]
        np.savez_compressed(folder/f"trend_w{int(width)}.npz",**trend)
        anchor=int(np.argmin(abs(times-.5*T)))
        initial=np.r_[xy[anchor],velocity[anchor]]
        times=times[anchor:];xy=xy[anchor:]
        selection=(times>=start)&(times<=end)
        diag=diagnostic(times,xy,T,start,end)
        windows.append({"window":width,"RF":diag})
        identity={k:cfg[k] for k in ("variant","protocol","ramp_periods","mesh_um","steps_per_fast_cycle","role")}
        rows.append({**identity,"window":width,"model":"RF","angle_rad_s":diag["precession_rad_s"],
            "turning_radius_m":diag["mean_turning_radius_m"],"period_s":diag["full_period_s"],
            "peaks":diag["radial_maxima_count"],"line_angle_residual_rms_rad":diag["line_angle_residual_rms_rad"],
            "position_RMS_pct":0.,"anchor_s":times[0]})
        predictions={}
        for label,mode in MODES.items():
            model=CachedChirpedModel(q,cfg["charge_C"],cfg["mass_kg"],drive,mode)
            path=folder/f"prediction_{label}_w{int(width)}.npz"
            meta=path.with_suffix(".json")
            fingerprint={"kernel":sha(ROOT/"src/three_phase_trap/chirped_effective.py"),
                "evaluation":sha(ROOT/"src/three_phase_trap/chirped_effective_fast.py"),
                "filter":sha(ROOT/"src/three_phase_trap/control_analysis.py"),"checkpoint":sha(folder/"checkpoint.json"),
                "window":width,"anchor_s":float(times[0]),"initial":initial.tolist(),"max_step_fraction":.01}
            if path.exists() and meta.exists() and read(meta)=={**fingerprint,"sha256":sha(path)}:
                with np.load(path) as data:
                    state=data["states"]
            else:
                state=integrate_chirped_averaged(model,initial,times,T)
                np.savez_compressed(path,time_s=times,states=state)
                write_json(meta,{**fingerprint,"sha256":sha(path)})
            predictions[label]=state
            measured=diagnostic(times,state[:,:2],T,start,end)
            windows[-1][label]=measured
            rows.append({**identity,"window":width,"model":label,"angle_rad_s":measured["precession_rad_s"],
                "turning_radius_m":measured["mean_turning_radius_m"],"period_s":measured["full_period_s"],
                "peaks":measured["radial_maxima_count"],"line_angle_residual_rms_rad":measured["line_angle_residual_rms_rad"],
                "position_RMS_pct":normalized_rms(state[selection,:2],xy[selection]),"anchor_s":times[0]})
        # Initial-map sensitivity: no endpoint information enters either start.
        nominal_path=folder/"prediction_I_nominal.npz"
        if width==1.:
            nominal=integrate_chirped_averaged(CachedChirpedModel(q,cfg["charge_C"],cfg["mass_kg"],drive),
                    cfg["slow_initial_SI"],np.r_[0.,times],T)[1:]
            np.savez_compressed(nominal_path,time_s=times,states=nominal)
            measured=diagnostic(times,nominal[:,:2],T,start,end)
            rows.append({**identity,"window":width,"model":"I_nominal","angle_rad_s":measured["precession_rad_s"],
                "turning_radius_m":measured["mean_turning_radius_m"],"period_s":measured["full_period_s"],
                "peaks":measured["radial_maxima_count"],"line_angle_residual_rms_rad":measured["line_angle_residual_rms_rad"],
                "position_RMS_pct":normalized_rms(nominal[selection,:2],xy[selection]),"anchor_s":0.})
        if cfg["variant"]=="m4":
            model=CachedChirpedModel(q,cfg["charge_C"],cfg["mass_kg"],drive)
            slow=np.column_stack((xy,trend["velocity_m_s"][anchor:]))
            for label,state in {"RF":slow,**predictions}.items():
                avec=np.array([model.vector_potential(p,clock) for p,clock in zip(state[:,:2],times)])
                mechanical=state[:,0]*state[:,3]-state[:,1]*state[:,2]
                angular=mechanical+state[:,0]*avec[:,1]-state[:,1]*avec[:,0]
                early=(times>=T)&(times<=1.9*T)
                scale=abs(float(np.mean(angular[early])))
                canonical.append({**identity,"window":width,"model":label,
                    "initial_mean_m2_s":float(np.mean(angular[early])),"tail_mean_m2_s":float(np.mean(angular[selection])),
                    "change_m2_s":float(np.mean(angular[selection])-np.mean(angular[early])),
                    "relative_change":float((np.mean(angular[selection])-np.mean(angular[early]))/scale),
                    "tail_std_m2_s":float(np.std(angular[selection]))})
                if width==1.:
                    np.savez_compressed(folder/f"canonical_{label}.npz",time_s=times,mechanical=mechanical,canonical=angular)
    result={"key":job["key"],"config":cfg,"rows":rows,"windows":windows,"canonical":canonical,
        "original_runner_verified_from_exact_snapshot":archived_runner,
        "checkpoint_sha256":sha(folder/"checkpoint.json"),"analysis_sha256":sha(Path(__file__))}
    write_json(folder/"analysis.json",result)
    print(f"Analyzed {cfg['variant']} {cfg['protocol']} k{cfg['ramp_periods']} h{cfg['mesh_um']} s{cfg['steps_per_fast_cycle']}",flush=True)
    return result


def analyze(workers,preview):
    index=read(OUT/"index.json")
    jobs=index["jobs"]
    if preview:
        jobs=[j for j in jobs if (ROOT/j["folder"]/"checkpoint.json").exists() and read(ROOT/j["folder"]/"checkpoint.json")["complete"]]
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(run_job,j) for j in jobs]):
            results.append(future.result())
    if preview:
        print(f"Preview complete: {len(results)} retained cases; per-case analysis.json saved",flush=True)
        return
    summarize(jobs,results)


def summarize(jobs,results):
    rows=[row for result in results for row in result["rows"]]
    canonical=[row for result in results for row in result["canonical"]]
    lookup={result["key"]:result for result in results}
    def get(result,label,width=1.):
        return next(r for r in result["rows"] if r["model"]==label and r["window"]==width)
    def matching(variant,protocol,k,mesh=50,steps=64,role="main"):
        return next(r for r in results if all(r["config"][name]==value for name,value in
            (("variant",variant),("protocol",protocol),("ramp_periods",k),("mesh_um",mesh),("steps_per_fast_cycle",steps),("role",role))))
    controls=[]
    for result in results:
        c=result["config"]
        if c["role"]=="main":
            continue
        nominal=matching(c["variant"],c["protocol"],c["ramp_periods"])
        for label in ("RF","B","F","I"):
            a,b=get(nominal,label),get(result,label)
            controls.append({"variant":c["variant"],"protocol":c["protocol"],"control":c["role"],"model":label,
                "angle_difference_rad_s":abs(a["angle_rad_s"]-b["angle_rad_s"]),
                "RMS_difference_pct":abs(a["position_RMS_pct"]-b["position_RMS_pct"])})
    budgets={v:max([r["angle_difference_rad_s"] for r in controls if r["variant"]==v and r["model"]=="RF"] or [0.]) for v in ("m4","N48","m4_m8")}
    budgets["m4_m8"]=budgets["N48"]  # explicitly an inherited observed budget
    contrasts=[]
    history=[]
    for job in jobs:
        c=job["config"]
        if c["role"]!="main" or c["protocol"].startswith("constant"):
            continue
        result=lookup[job["key"]]
        reference=matching(c["variant"],"constant80" if c["protocol"]=="up" else "constant100",0.)
        start,end=interval(c)
        reference_diags={}
        model_reference={}
        refjob=next(j for j in jobs if j["key"]==reference["key"])
        for width in (1.,2.):
            with np.load(ROOT/refjob["folder"]/f"trend_w{int(width)}.npz") as data:
                reference_diags[width]=diagnostic(data["time_s"],data["position_m"],c["reference_period_s"],start,end)
            for label in ("B","F","I"):
                with np.load(ROOT/refjob["folder"]/f"prediction_{label}_w{int(width)}.npz") as data:
                    model_reference[(label,width)]=diagnostic(data["time_s"],data["states"][:,:2],c["reference_period_s"],start,end)
        with np.load(ROOT/refjob["folder"]/"prediction_I_nominal.npz") as data:
            model_reference[("I_nominal",1.)]=diagnostic(data["time_s"],data["states"][:,:2],c["reference_period_s"],start,end)
        with np.load(ROOT/refjob["folder"]/"trend_w1.npz") as data:
            ref_peaks,ref_angles=turning_axis(data["time_s"],data["position_m"],c["reference_period_s"])
        ref_axis=CubicSpline(ref_peaks,ref_angles)
        for label in ("RF","F","I"):
            path=ROOT/job["folder"]/("trend_w1.npz" if label=="RF" else f"prediction_{label}_w1.npz")
            with np.load(path) as data:
                time=data["time_s"]
                xy=data["position_m"] if label=="RF" else data["states"][:,:2]
                peaks,angles=turning_axis(time,xy,c["reference_period_s"])
            selected=(peaks>=start)&(peaks<=end)&(peaks>=ref_peaks[0])&(peaks<=ref_peaks[-1])
            offset=(angles[selected]-ref_axis(peaks[selected])+np.pi/2)%np.pi-np.pi/2
            own_offset=offset
            if label!="RF":
                with np.load(ROOT/refjob["folder"]/f"prediction_{label}_w1.npz") as d:
                    own_peaks,own_angles=turning_axis(d["time_s"],d["states"][:,:2],c["reference_period_s"])
                own_axis=CubicSpline(own_peaks,own_angles)
                own_offset=(angles[selected]-own_axis(peaks[selected])+np.pi/2)%np.pi-np.pi/2
            history.append({"variant":c["variant"],"protocol":c["protocol"],"ramp_periods":c["ramp_periods"],
                "model":label,"axis_offset_vs_same_age_control_rad":float(np.mean(offset)),
                "axis_offset_span_rad":float(np.ptp(offset)),"offset_peak_count":int(selected.sum()),
                "axis_offset_vs_own_constant_rad":float(np.mean(own_offset))})
        observed=get(result,"RF")["angle_rad_s"]
        delta=observed-reference_diags[1.]["precession_rad_s"]
        rf_window=abs(observed-get(result,"RF",2.)["angle_rad_s"])
        for label in ("B","F","I","I_nominal"):
            prediction=get(result,label)
            model_window=abs(prediction["angle_rad_s"]-get(result,label,2.)["angle_rad_s"]) if label!="I_nominal" else 0.
            sensitivity=rf_window+model_window+budgets[c["variant"]]
            threshold=max(.05*abs(delta),2*sensitivity)
            error=abs(prediction["angle_rad_s"]-observed)
            predicted_delta=prediction["angle_rad_s"]-model_reference[(label,1.)]["precession_rad_s"]
            response_error=abs(predicted_delta-delta)
            response_sensitivity=sensitivity+abs(reference_diags[1.]["precession_rad_s"]-reference_diags[2.]["precession_rad_s"])
            if label!="I_nominal":
                response_sensitivity+=abs(model_reference[(label,1.)]["precession_rad_s"]-model_reference[(label,2.)]["precession_rad_s"])
            response_threshold=max(.05*abs(delta),2*response_sensitivity)
            rf_delta_wide=get(result,"RF",2.)["angle_rad_s"]-reference_diags[2.]["precession_rad_s"]
            observed_paired_window=abs(delta-rf_delta_wide)
            model_paired_window=abs(predicted_delta-(get(result,label,2.)["angle_rad_s"]-model_reference[(label,2.)]["precession_rad_s"])) if label!="I_nominal" else 0.
            contrasts.append({"variant":c["variant"],"protocol":c["protocol"],"ramp_periods":c["ramp_periods"],"model":label,
                "RF_angle_rad_s":observed,"RF_constant_same_age_angle_rad_s":reference_diags[1.]["precession_rad_s"],
                "RF_delta_rad_s":delta,"prediction_angle_rad_s":prediction["angle_rad_s"],
                "angle_error_rad_s":error,"angle_sensitivity_rad_s":sensitivity,"threshold_rad_s":threshold,
                "angle_agreement_pass":error<=threshold,"position_RMS_pct":prediction["position_RMS_pct"]})
            contrasts[-1].update(prediction_delta_rad_s=predicted_delta,response_error_rad_s=response_error,
                response_sensitivity_rad_s=response_sensitivity,response_threshold_rad_s=response_threshold,
                secondary_response_pass=response_error<=response_threshold)
            contrasts[-1].update(RF_paired_window_difference_rad_s=observed_paired_window,
                model_paired_window_difference_rad_s=model_paired_window,
                direct_paired_sensitivity_rad_s=observed_paired_window+model_paired_window+budgets[c["variant"]])
    improvements=[]
    for row in contrasts:
        if row["model"]!="I":
            continue
        f=next(r for r in contrasts if all(r[k]==row[k] for k in ("variant","protocol","ramp_periods")) and r["model"]=="F")
        improvements.append({k:row[k] for k in ("variant","protocol","ramp_periods")}|{
            "F_angle_error_rad_s":f["angle_error_rad_s"],"I_angle_error_rad_s":row["angle_error_rad_s"],
            "angle_improvement_rad_s":f["angle_error_rad_s"]-row["angle_error_rad_s"],
            "two_sensitivity_rad_s":2*(f["angle_sensitivity_rad_s"]+row["angle_sensitivity_rad_s"]),
            "improvement_resolved":f["angle_error_rad_s"]-row["angle_error_rad_s"]>2*(f["angle_sensitivity_rad_s"]+row["angle_sensitivity_rad_s"]),
            "F_position_RMS_pct":f["position_RMS_pct"],"I_position_RMS_pct":row["position_RMS_pct"]})
        improvements[-1].update(F_response_error_rad_s=f["response_error_rad_s"],I_response_error_rad_s=row["response_error_rad_s"],
            response_improvement_resolved=f["response_error_rad_s"]-row["response_error_rad_s"]>2*(f["response_sensitivity_rad_s"]+row["response_sensitivity_rad_s"]))
    write_csv(OUT/"slow_predictions.csv",rows)
    write_csv(OUT/"angular_response.csv",contrasts)
    write_csv(OUT/"model_improvement.csv",improvements)
    write_csv(OUT/"canonical_momentum.csv",canonical)
    write_csv(OUT/"numerical_controls.csv",controls)
    write_csv(OUT/"history_offsets.csv",history)
    write_json(OUT/"analysis_completion.json",{"cases":len(results),"analysis_sha256":sha(Path(__file__)),
        "index_sha256":sha(OUT/"index.json"),"checkpoint_sha256":{r["key"]:r["checkpoint_sha256"] for r in results},
        "observed_angle_control_budgets":budgets,"scope":"r4mm phase0 ABC finite panel; pre-ramp anchor, no force fitting",
        "I_passed":sum(r["angle_agreement_pass"] for r in contrasts if r["model"]=="I"),
        "I_total":sum(r["model"]=="I" for r in contrasts),"resolved_improvements":sum(r["improvement_resolved"] for r in improvements),
        "I_secondary_response_passed":sum(r["secondary_response_pass"] for r in contrasts if r["model"]=="I"),
        "secondary_resolved_improvements":sum(r["response_improvement_resolved"] for r in improvements)})
    plot(contrasts,improvements,jobs)
    print(json.dumps({"cases":len(results),"budgets":budgets,"I_absolute_passed":sum(r["angle_agreement_pass"] for r in contrasts if r["model"]=="I"),
        "I_secondary_response_passed":sum(r["secondary_response_pass"] for r in contrasts if r["model"]=="I"),
        "transition_cases":sum(r["model"]=="I" for r in contrasts)},indent=2),flush=True)


def plot(contrasts,improvements,jobs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for col,variant in enumerate(("m4","N48")):
        cases=[("down",1.),("down",5.),("down",15.),("up",1.),("up",5.),("cycle",1.),("cycle",5.)]
        for label,marker in (("F","x"),("I","o")):
            data=[next(r for r in contrasts if (r["variant"],r["protocol"],r["ramp_periods"],r["model"])==(variant,p,k,label)) for p,k in cases]
            axes[0,col].plot(range(len(cases)),[r["prediction_angle_rad_s"] for r in data],marker+"-",label=label,lw=.8)
            axes[1,col].semilogy(range(len(cases)),[max(r["position_RMS_pct"],1e-8) for r in data],marker+"-",label=label,lw=.8)
        axes[0,col].plot(range(len(cases)),[next(r for r in contrasts if (r["variant"],r["protocol"],r["ramp_periods"],r["model"])==(variant,p,k,"I"))["RF_angle_rad_s"] for p,k in cases],"k+",ms=9,label="RF")
        axes[0,col].set(title=variant,ylabel="Final local line-angle slope (rad/s)")
        axes[1,col].set(ylabel="Slow position RMS / 4 mm (%)")
        for ax in axes[:,col]:
            ax.set_xticks(range(len(cases)),[f"{p}\n{k:g}T" for p,k in cases],fontsize=8)
            ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(OUT/"mechanism_comparison.png",dpi=180)
    fig.savefig(OUT/"mechanism_comparison.pdf")
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for col,variant in enumerate(("m4","N48")):
        cases=[("down",1.),("down",5.),("down",15.),("up",1.),("up",5.),("cycle",1.),("cycle",5.)]
        for label,marker in (("F","x"),("I","o")):
            data=[next(r for r in contrasts if (r["variant"],r["protocol"],r["ramp_periods"],r["model"])==(variant,p,k,label)) for p,k in cases]
            axes[0,col].plot(range(len(cases)),[r["prediction_delta_rad_s"] for r in data],marker+"-",label=label,lw=.8)
            axes[1,col].semilogy(range(len(cases)),[max(r["response_error_rad_s"],1e-7) for r in data],marker+"-",label=label,lw=.8)
        data=[next(r for r in contrasts if (r["variant"],r["protocol"],r["ramp_periods"],r["model"])==(variant,p,k,"I")) for p,k in cases]
        axes[0,col].plot(range(len(cases)),[r["RF_delta_rad_s"] for r in data],"k+",label="RF",ms=9)
        axes[1,col].semilogy(range(len(cases)),[r["response_threshold_rad_s"] for r in data],"k:",label="Diagnostic threshold")
        axes[0,col].set(title=variant,ylabel="Slope change vs own constant control (rad/s)")
        axes[1,col].set(ylabel="Paired-response absolute error (rad/s)")
        for ax in axes[:,col]:
            ax.set_xticks(range(len(cases)),[f"{p}\n{k:g}T" for p,k in cases],fontsize=8)
            ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(OUT/"paired_response.png",dpi=180)
    fig.savefig(OUT/"paired_response.pdf")
    plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True,layout="constrained")
    job=next(j for j in jobs if (j["config"]["variant"],j["config"]["protocol"],j["config"]["ramp_periods"],j["config"]["role"])==("m4","down",5.,"main"))
    for label in ("RF","F","I"):
        with np.load(ROOT/job["folder"]/f"canonical_{label}.npz") as d:
            for ax,metric in zip(axes,("mechanical","canonical")):
                ax.plot(d["time_s"]*1e3,d[metric],label=label,lw=.8)
    for ax in axes:
        ax.axvspan(2*job["config"]["reference_period_s"]*1e3,7*job["config"]["reference_period_s"]*1e3,color="grey",alpha=.15)
        ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel("Mechanical Lz / mass (m²/s)")
    axes[1].set(ylabel="Canonical Pθ / mass (m²/s)",xlabel="Time (ms)")
    fig.savefig(OUT/"canonical_memory.png",dpi=180)
    fig.savefig(OUT/"canonical_memory.pdf")
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    analyze(args.workers,args.preview)
