"""Analyze finite AM response, including all escaped/incomplete outcomes."""
from __future__ import annotations
import argparse,json,os
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np
from scipy.integrate import quad
from scipy.signal import find_peaks
from run_article_control_stage5 import ROOT,OUT,RATIOS,DEPTHS,get_field,verify
from run_article_control_pilot import sha,write_json,write_csv
from three_phase_trap.amplitude_modulation import AMPulseDrive,radial_power_response
from three_phase_trap.control_analysis import phase_aware_trend,radial_turning_diagnostics


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def forecast():
    """Freeze unfitted radial predictions without reading RF endpoints."""
    rows=[]
    index=OUT/"map_index.json"
    for job in read(index)["jobs"]:
        cfg=job["config"];T=cfg["reference_period_s"]
        drive=AMPulseDrive(**cfg["drive"])
        time=np.linspace(0.,cfg["horizon_s"],int(np.ceil(cfg["horizon_s"]/T*400))+1)
        result=radial_power_response(drive,6 if cfg["scheme"]=="R" else 10,T,time)
        selected=(time>=cfg["tail_start_s"]+4/cfg["reference_frequency_Hz"])&(time<=cfg["horizon_s"]-4/cfg["reference_frequency_Hz"])
        rows.append({"key":job["key"],"scheme":cfg["scheme"],"role":cfg["role"],"depth":cfg["depth"],
            "frequency_ratio":cfg["frequency_ratio"],"post_energy_ratio":float(np.mean(result["unmodulated_energy_ratio"][selected]))})
    metadata={"source_index_sha256":sha(index),"model_sha256":sha(ROOT/"src/three_phase_trap/amplitude_modulation.py"),
              "scope":"no RF endpoint input; only previously measured unmodulated period and p=6/10","rows":rows}
    path=OUT/"radial_forecast.json"
    if path.exists() and read(path)!=metadata:
        raise ValueError("frozen radial forecast differs")
    write_json(path,metadata)
    write_csv(OUT/"radial_forecast.csv",rows)
    print("Frozen radial predictions for",len(rows),"cases",flush=True)


def load_any(job):
    folder=ROOT/job["folder"];cfg=job["config"]
    cp=read(folder/"checkpoint.json")
    if not cp["complete"]:
        raise ValueError("incomplete run: "+job["key"])
    time,states=[],[]
    for i,segment in enumerate(cp["segments"]):
        path=folder/segment["file"]
        if sha(path)!=segment["sha256"]:
            raise ValueError("dense segment changed")
        with np.load(path) as data:
            time.append(data["reference_cycles"][int(i>0):]/cfg["reference_frequency_Hz"])
            states.append(data["states"][int(i>0):])
    return cp,np.concatenate(time),np.concatenate(states)


def run_job(job):
    cfg=job["config"];folder=ROOT/job["folder"]
    verify(cfg)
    cp,t,full=load_any(job)
    drive=AMPulseDrive(**cfg["drive"])
    T=cfg["reference_period_s"]
    q,_=get_field(cfg["scheme"],cfg["mesh_um"])
    windows={}
    for width in (1.,2.):
        trend=phase_aware_trend(t,full[:,:2]*cfg["length_m"],drive.phase(t),centre_stride=32,half_window_cycles=width)
        np.savez_compressed(folder/f"trend_w{int(width)}.npz",**trend)
        times,xy,velocity=trend["time_s"],trend["position_m"],trend["velocity_m_s"]
        energy=.5*cfg["mass_kg"]*np.sum(velocity**2,axis=1)+250.**2*q.pseudo(xy,cfg["charge_C"],cfg["mass_kg"],2*np.pi*cfg["reference_frequency_Hz"])
        pre=(times>=.1*T)&(times<=.9*T)
        post=(times>=cfg["tail_start_s"]+4/cfg["reference_frequency_Hz"])&(times<=cfg["horizon_s"]-4/cfg["reference_frequency_Hz"])
        if not pre.any():
            raise ValueError("insufficient initial hold")
        radius=np.linalg.norm(xy,axis=1)
        window={"pre_energy_J":float(np.mean(energy[pre])),"post_energy_J":None,"post_pre_gain":None,
            "post_energy_relative_std":None,"post_peak_radius_m":None,"post_max_slow_radius_m":None,
            "post_peak_count":0,"unmodulated_period_s":None,"unmodulated_period_relative_std":None}
        if cp["status"]=="retained":
            if post.sum()<16:
                raise ValueError("insufficient final hold")
            peaks=find_peaks(radius,prominence=.1*cfg["radius_mm"]*1e-3)[0]
            peaks=peaks[post[peaks]]
            window.update(post_energy_J=float(np.mean(energy[post])),post_pre_gain=float(np.mean(energy[post])/np.mean(energy[pre])),
                post_energy_relative_std=float(np.std(energy[post])/np.mean(energy[post])),
                post_peak_radius_m=float(np.mean(radius[peaks])) if len(peaks) else None,
                post_max_slow_radius_m=float(np.max(radius[post])),post_peak_count=len(peaks))
            if cfg["kind"]=="constant":
                diag=radial_turning_diagnostics(trend,T)
                window.update(unmodulated_period_s=diag["full_period_s"],unmodulated_period_relative_std=diag["period_relative_std"])
        windows[str(width)]=window
        np.savez_compressed(folder/f"energy_w{int(width)}.npz",time_s=times,energy_J=energy,pre=pre,post=post)
    radial_time=np.linspace(0.,cfg["horizon_s"],int(np.ceil(cfg["horizon_s"]/T*400))+1)
    radial=radial_power_response(drive,6 if cfg["scheme"]=="R" else 10,T,radial_time)
    post=(radial_time>=cfg["tail_start_s"]+4/cfg["reference_frequency_Hz"])&(radial_time<=cfg["horizon_s"]-4/cfg["reference_frequency_Hz"])
    radial_gain=float(np.mean(radial["unmodulated_energy_ratio"][post]))
    np.savez_compressed(folder/"radial_response.npz",**radial)
    knots=[drive.pulse_start_s,drive.pulse_start_s+drive.rise_duration_s,
           drive.pulse_end_s-drive.rise_duration_s,drive.pulse_end_s]
    dose=quad(lambda clock:(drive.sample(clock)[1]/250.)**2,0.,cfg["horizon_s"],points=knots,
              epsabs=1e-14,epsrel=1e-10,limit=300)[0]
    result={"key":job["key"],"config":cfg,"status":cp["status"],"exit_time_s":cp["exit_time_s"],
        "sampled_max_radius_m":cp["sampled_max_radius_rho"]*cfg["length_m"],"windows":windows,
        "radial_model_post_pre_gain":radial_gain,"normalized_U2_dose_s":dose,
        "checkpoint_sha256":sha(folder/"checkpoint.json"),"analysis_sha256":sha(Path(__file__))}
    write_json(folder/"am_analysis.json",result)
    print(f"Analyzed {cfg['scheme']} {cfg['role']} d{cfg['depth']} a{cfg['frequency_ratio']} {cp['status']}",flush=True)
    return result


def calibrate(results):
    def signature(cfg):
        return cfg["scheme"],cfg["radius_mm"],cfg["rf_phase_deg"],cfg["plateau_periods"]
    def reference(result,kind):
        cfg=result["config"]
        candidates=[r for r in results if r["config"]["kind"]==kind and signature(r["config"])==signature(cfg)
            and (kind=="constant" or r["config"]["depth"]==cfg["depth"])]
        # A fixed h50/64 reference is shared by numerical controls.
        candidates=[r for r in candidates if r["config"]["mesh_um"]==50 and r["config"]["steps_per_fast_cycle"]==64]
        if len(candidates)!=1:
            raise ValueError(f"one {kind} reference required for {result['key']}: {len(candidates)}")
        if candidates[0]["status"]!="retained":
            raise ValueError("reference escaped: cannot normalize final energy")
        return candidates[0]
    rows=[]
    for result in results:
        cfg=result["config"]
        constant=reference(result,"constant")
        power=reference(result,"power") if cfg["depth"] else constant
        row={"key":result["key"],**{k:cfg[k] for k in ("scheme","kind","role","depth","frequency_ratio","radius_mm",
             "rf_phase_deg","am_phase_rad","plateau_periods","mesh_um","steps_per_fast_cycle")},
             "status":result["status"],"exit_time_s":result["exit_time_s"],"horizon_s":cfg["horizon_s"],
             "sampled_max_radius_m":result["sampled_max_radius_m"],"post_energy_ratio":None,
             "energy_excess_vs_power":None,"energy_window_sensitivity":None,"conservative_energy_window_sensitivity":None,
             "radius_ratio_vs_constant":None,"post_peak_count":result["windows"]["1.0"]["post_peak_count"],
             "post_energy_relative_std":result["windows"]["1.0"]["post_energy_relative_std"],
             "radial_model_post_energy_ratio":result["radial_model_post_pre_gain"]/constant["radial_model_post_pre_gain"],
             "radial_model_excess_vs_power":(result["radial_model_post_pre_gain"]-power["radial_model_post_pre_gain"])/constant["radial_model_post_pre_gain"],
             "actual_U2_dose_ratio_vs_power":result["normalized_U2_dose_s"]/power["normalized_U2_dose_s"],
             "actual_frequency_ratio":cfg["drive"]["modulation_frequency_hz"]*constant["windows"]["1.0"]["unmodulated_period_s"]}
        if result["status"]=="retained":
            values={}
            for w in ("1.0","2.0"):
                own=result["windows"][w]["post_pre_gain"]
                baseline=constant["windows"][w]["post_pre_gain"]
                pc=power["windows"][w]["post_pre_gain"]
                values[w]=(own/baseline,(own-pc)/baseline)
            row.update(post_energy_ratio=values["1.0"][0],energy_excess_vs_power=values["1.0"][1],
                energy_window_sensitivity=abs(values["1.0"][1]-values["2.0"][1]))
            a,b=result["windows"]["1.0"]["post_pre_gain"],result["windows"]["2.0"]["post_pre_gain"]
            p1,p2=power["windows"]["1.0"]["post_pre_gain"],power["windows"]["2.0"]["post_pre_gain"]
            c1,c2=constant["windows"]["1.0"]["post_pre_gain"],constant["windows"]["2.0"]["post_pre_gain"]
            row["conservative_energy_window_sensitivity"]=(abs(a-b)+abs(p1-p2)+abs(values["1.0"][1])*abs(c1-c2))/abs(c1)
            r0=constant["windows"]["1.0"]["post_peak_radius_m"]
            r=result["windows"]["1.0"]["post_peak_radius_m"]
            if r0 and r:
                row["radius_ratio_vs_constant"]=r/r0
        rows.append(row)
    return sorted(rows,key=lambda row:row["key"])


def summarize(rows,results,stage):
    numerical=[]
    budget={s:0. for s in ("R","D")}
    for row in rows:
        if row["role"] not in ("step","mesh"):
            continue
        nominal=next(r for r in rows if r["role"]=="map" and all(r[k]==row[k] for k in ("scheme","depth","frequency_ratio")))
        difference=abs(row["energy_excess_vs_power"]-nominal["energy_excess_vs_power"]) if row["status"]==nominal["status"]=="retained" else None
        numerical.append({"scheme":row["scheme"],"control":row["role"],"status_equal":row["status"]==nominal["status"],
             "energy_excess_difference":difference,"radius_ratio_difference":abs(row["radius_ratio_vs_constant"]-nominal["radius_ratio_vs_constant"]) if row["radius_ratio_vs_constant"] and nominal["radius_ratio_vs_constant"] else None})
        if difference is not None:
            budget[row["scheme"]]=max(budget[row["scheme"]],difference)
    for row in rows:
        row["observed_numerical_budget"]=budget[row["scheme"]]
        if row["energy_excess_vs_power"] is None:
            row["significant_energy_response"]=False
        else:
            row["significant_energy_response"]=abs(row["energy_excess_vs_power"])>=.1 and abs(row["energy_excess_vs_power"])>2*(row["energy_window_sensitivity"]+budget[row["scheme"]])
        row["radial_model_absolute_error"]=abs(row["energy_excess_vs_power"]-row["radial_model_excess_vs_power"]) if row["energy_excess_vs_power"] is not None else None
        row["radial_model_relative_error"]=row["radial_model_absolute_error"]/abs(row["energy_excess_vs_power"]) if row["energy_excess_vs_power"] is not None and abs(row["energy_excess_vs_power"])>=.1 else None
    transfers=[]
    if stage=="all":
        chosen=read(OUT/"selection.json")["frequency_ratios"]
        for row in rows:
            if row["role"] not in ("rf_phase","radius","duration"):
                continue
            nominal=next(r for r in rows if r["role"]=="map" and r["scheme"]==row["scheme"] and r["depth"]==.05 and r["frequency_ratio"]==chosen[row["scheme"]])
            same_sign=row["energy_excess_vs_power"]*nominal["energy_excess_vs_power"]>0 if row["energy_excess_vs_power"] is not None and nominal["energy_excess_vs_power"] is not None else False
            transfers.append({"scheme":row["scheme"],"condition":row["role"],"status":row["status"],
                "energy_excess":row["energy_excess_vs_power"],"nominal_energy_excess":nominal["energy_excess_vs_power"],
                "same_sign":same_sign,"significant_response":row["significant_energy_response"],
                "transfer_pass":row["status"]=="retained" and same_sign and row["significant_energy_response"]})
        write_csv(OUT/"transfer_checks.csv",transfers)
    peaks=[]
    for scheme in ("R","D"):
        for depth in DEPTHS:
            panel=sorted([r for r in rows if r["scheme"]==scheme and r["role"]=="map" and r["depth"]==depth],key=lambda r:r["frequency_ratio"])
            retained=[r for r in panel if r["status"]=="retained"]
            if not retained:
                continue
            best=max(retained,key=lambda r:r["energy_excess_vs_power"])
            idx=panel.index(best)
            interior=0<idx<len(panel)-1
            resolved=interior and all(neighbor["status"]=="retained" and best["energy_excess_vs_power"]-neighbor["energy_excess_vs_power"]>2*(best["energy_window_sensitivity"]+neighbor["energy_window_sensitivity"]+2*budget[scheme]) for neighbor in panel[max(0,idx-1):idx]+panel[idx+1:idx+2])
            peaks.append({"scheme":scheme,"depth":depth,"best_tested_ratio":best["frequency_ratio"],
                "energy_excess":best["energy_excess_vs_power"],"interior_peak_resolved":bool(resolved),
                "significant_response":best["significant_energy_response"]})
    write_csv(OUT/("map_metrics.csv" if stage=="map" else "all_metrics.csv"),rows)
    write_csv(OUT/f"{stage}_peaks.csv",peaks)
    if numerical:
        write_csv(OUT/"numerical_controls.csv",numerical)
    periods=[]
    for result in results:
        c=result["config"]
        if c["kind"]=="constant":
            periods.append({"scheme":c["scheme"],"radius_mm":c["radius_mm"],"rf_phase_deg":c["rf_phase_deg"],
                "plateau_periods":c["plateau_periods"],"timing_period_s":c["reference_period_s"],
                "measured_period_s":result["windows"]["1.0"]["unmodulated_period_s"],
                "relative_period_std":result["windows"]["1.0"]["unmodulated_period_relative_std"]})
    write_csv(OUT/f"{stage}_baseline_periods.csv",periods)
    write_json(OUT/f"{stage}_analysis_completion.json",{"cases":len(results),"retained":sum(r["status"]=="retained" for r in results),
        "escaped":sum(r["status"]=="escaped" for r in results),"analysis_sha256":sha(Path(__file__)),
        "checkpoint_sha256":{r["key"]:r["checkpoint_sha256"] for r in results},"observed_numerical_budgets":budget,
        "numerical_status_agreement":all(r["status_equal"] for r in numerical) if numerical else None,
        "scope":"finite single-launch AM panel; leading energy proxy; scheme-specific physical horizons"})
    plot(rows,stage)
    plot_radial(rows,stage)
    if stage=="all":
        plot_validation(rows)
    print(json.dumps({"stage":stage,"cases":len(results),"budgets":budget,"peaks":peaks},indent=2),flush=True)


def plot(rows,stage):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    panels={}
    for scheme in ("R","D"):
        data=np.full((len(DEPTHS),len(RATIOS)),np.nan)
        for i,d in enumerate(DEPTHS):
            for j,a in enumerate(RATIOS):
                row=next(r for r in rows if r["scheme"]==scheme and r["role"]=="map" and r["depth"]==d and r["frequency_ratio"]==a)
                if row["energy_excess_vs_power"] is not None:
                    data[i,j]=100*row["energy_excess_vs_power"]
        panels[scheme]=data
    limit=max(10.,max(float(np.nanmax(abs(data))) for data in panels.values()))
    for ax,scheme in zip(axes,("R","D")):
        cmap=plt.get_cmap("RdBu_r").copy();cmap.set_bad("lightgrey")
        im=ax.imshow(panels[scheme],origin="lower",aspect="auto",cmap=cmap,vmin=-limit,vmax=limit)
        ax.set_xticks(range(len(RATIOS)),[f"{a:g}" for a in RATIOS])
        ax.set_yticks(range(len(DEPTHS)),[f"{d:g}" for d in DEPTHS])
        ax.set(title=scheme,xlabel="AM frequency × initial full period",ylabel="Voltage modulation depth")
        for i in range(len(DEPTHS)):
            for j in range(len(RATIOS)):
                value=panels[scheme][i,j]
                ax.text(j,i,"escape" if np.isnan(value) else f"{value:+.1f}",ha="center",va="center",fontsize=8,
                        color="white" if np.isfinite(value) and abs(value)>.65*limit else "black")
    fig.colorbar(im,ax=axes,label="Final energy excess over power control (% of initial proxy)",shrink=.85)
    fig.savefig(OUT/f"{stage}_am_map.png",dpi=180)
    fig.savefig(OUT/f"{stage}_am_map.pdf")
    plt.close(fig)


def plot_validation(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chosen=read(OUT/"selection.json")["frequency_ratios"]
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for col,scheme in enumerate(("R","D")):
        nominal=next(r for r in rows if r["scheme"]==scheme and r["role"]=="map" and r["depth"]==.05 and r["frequency_ratio"]==chosen[scheme])
        panel=sorted([nominal]+[r for r in rows if r["scheme"]==scheme and r["role"]=="am_phase"],key=lambda r:r["am_phase_rad"])
        x=[r["am_phase_rad"]/np.pi for r in panel]
        axes[0,col].errorbar(x,[100*r["energy_excess_vs_power"] if r["energy_excess_vs_power"] is not None else np.nan for r in panel],
            yerr=[100*(r["energy_window_sensitivity"]+r["observed_numerical_budget"]) if r["energy_window_sensitivity"] is not None else 0 for r in panel],fmt="o-",capsize=3,label="RF")
        axes[0,col].plot(x,[100*r["radial_model_excess_vs_power"] for r in panel],"x--",label="Radial model")
        axes[0,col].axhline(0,color="grey",lw=.7)
        axes[0,col].set(title=f"{scheme}: selected α={chosen[scheme]:g}, d=0.05",xlabel="AM phase / π",ylabel="Final energy excess (%)")
        axes[0,col].legend(fontsize=8)
        transfers=[nominal]+[next(r for r in rows if r["scheme"]==scheme and r["role"]==role) for role in ("rf_phase","radius","duration")]
        axes[1,col].bar(range(4),[100*r["energy_excess_vs_power"] if r["energy_excess_vs_power"] is not None else np.nan for r in transfers],color="C0",alpha=.75)
        axes[1,col].plot(range(4),[100*r["radial_model_excess_vs_power"] for r in transfers],"kx",label="Radial model")
        axes[1,col].set_xticks(range(4),["Nominal","RF phase 90°","r=4.5 mm","8T plateau"],rotation=12,fontsize=8)
        axes[1,col].set_ylabel("Final energy excess (%)")
        for ax in axes[:,col]:
            ax.grid(alpha=.2)
    fig.savefig(OUT/"am_validation.png",dpi=180)
    fig.savefig(OUT/"am_validation.pdf")
    plt.close(fig)


def plot_radial(rows,stage):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,scheme in zip(axes,("R","D")):
        for depth in DEPTHS:
            panel=sorted([r for r in rows if r["scheme"]==scheme and r["role"]=="map" and r["depth"]==depth],key=lambda r:r["frequency_ratio"])
            x=[r["frequency_ratio"] for r in panel]
            y=[100*r["energy_excess_vs_power"] if r["energy_excess_vs_power"] is not None else np.nan for r in panel]
            ax.plot(x,y,"o-",label=f"RF d={depth:g}",lw=.8,ms=4)
            ax.plot(x,[100*r["radial_model_excess_vs_power"] for r in panel],"--",color=ax.lines[-1].get_color(),lw=.8)
        ax.axhline(0,color="grey",lw=.7);ax.axvline(2,color="grey",ls=":",lw=.7)
        ax.set(title=scheme,xlabel="AM frequency × initial full period",ylabel="Final energy excess (%)")
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(OUT/f"{stage}_radial_comparison.png",dpi=180)
    fig.savefig(OUT/f"{stage}_radial_comparison.pdf")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("map","all"),required=True)
    parser.add_argument("--workers",type=int,default=6)
    parser.add_argument("--preview",action="store_true")
    parser.add_argument("--forecast-only",action="store_true")
    args=parser.parse_args()
    if args.forecast_only:
        forecast()
        return
    jobs=read(OUT/"map_index.json")["jobs"]
    if args.stage=="all":
        selected=read(OUT/"selection.json")
        if sha(OUT/"map_metrics.csv")!=selected["map_metrics_sha256"]:
            raise ValueError("discovery table changed after selection")
        validation=read(OUT/"validation_index.json")["jobs"]
        if any(j["config"]["selection_sha256"]!=sha(OUT/"selection.json") for j in validation):
            raise ValueError("validation selection fingerprint differs")
        jobs+=validation
    if args.preview:
        jobs=[j for j in jobs if (ROOT/j["folder"]/"checkpoint.json").exists() and read(ROOT/j["folder"]/"checkpoint.json")["complete"]]
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run_job,j) for j in jobs]):
            results.append(future.result())
    if args.preview:
        print(f"Preview: {len(results)} completed cases analyzed",flush=True)
    else:
        summarize(calibrate(results),sorted(results,key=lambda r:r["key"]),args.stage)


if __name__=="__main__":
    main()
