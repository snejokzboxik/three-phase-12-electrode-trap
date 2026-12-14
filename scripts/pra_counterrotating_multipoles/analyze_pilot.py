"""Audit pilot completeness, paired effects and measured costs; no new trajectories."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

import run_pilot as run

ROOT,OUT=run.ROOT,run.OUT
ANALYSIS=OUT/"analysis"


def write_csv(name,rows):
    (ANALYSIS/name).write_bytes(run.csv_data(rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-manifest",action="store_true")
    parser.add_argument("--verify-manifest",action="store_true")
    args=parser.parse_args()
    if args.verify_manifest:
        run.check_inputs()
        entries=run.read_json(OUT/"MANIFEST_SHA256_stage_C.json")
        for relative,expected in entries.items():
            path=(ROOT/relative).resolve()
            if not path.is_relative_to(ROOT.resolve()) or run.sha(path)!=expected["sha256"] or path.stat().st_size!=expected["bytes"]:
                raise RuntimeError(f"Stage C artifact changed: {relative}")
        audit=run.read_json(ANALYSIS/"stage_C_audit.json")
        print(json.dumps(dict(status=audit["status"],manifest_files=len(entries),pilot_RF_outcomes=audit["pilot_RF_outcomes"],
                              unresolved=audit["unresolved"]),indent=2))
        return
    preflight,cases=run.load_cases()
    ANALYSIS.mkdir(exist_ok=True)
    raw=[];summary=[];bycase={};modelkeys={}
    radius_error=0.
    unresolved=0
    for cid,cfg,model,starts in cases:
        rows=[]
        for start in starts:
            identifier=int(start["id"])
            path=OUT/f"cases/{cid}/outcomes/{identifier:04d}.json"
            row=run.read_json(path)
            if row["case_id"]!=cid or row["id"]!=identifier or row["config_sha256"]!=run.digest(cfg):
                raise RuntimeError("Output/config identity mismatch")
            if row["status"] not in ("retained","escaped","initial_exit","numerical_error") or not row.get("complete"):
                raise RuntimeError("Missing/invalid/uncompleted pilot outcome")
            if row["status"]=="retained" and abs(row["reached_RF"]-1000)>1e-7:
                raise RuntimeError("Censoring before 1000 RF")
            if len(row["final_state"])!=4 or not np.all(np.isfinite(row["final_state"])):
                raise RuntimeError("Nonfinite or incomplete final state")
            if row["status"]=="escaped":
                if not 0<=row["first_exit_RF"]<=1000 or abs(row["reached_RF"]-row["first_exit_RF"])>1e-10:
                    raise RuntimeError("Exit outside horizon")
                radius_error=max(radius_error,abs(np.linalg.norm(row["final_state"][:2])-1))
            unresolved+=row["status"]=="numerical_error"
            mode=cfg["mode"]
            raw.append(dict(case_id=cid,p=mode["p"],n=mode["n"],beta=mode["beta"],g=mode["g"],eta=mode["eta"],
                launch_protocol="fixed_centre",phase_rad=mode["phase_rad"],replicate=row["replicate"],seed=row["seed"],id=identifier,
                centre_x=start["centre_x"],centre_y=start["centre_y"],centre_vx_tau=start["centre_vx_tau"],centre_vy_tau=start["centre_vy_tau"],
                lab_x=start["lab_x"],lab_y=start["lab_y"],lab_vx_tau=start["lab_vx_tau"],lab_vy_tau=start["lab_vy_tau"],
                margin_Estar=start["margin_Estar"],energetic_class=start["energetic_class"],status_rf=row["status"],first_exit_RF=row["first_exit_RF"],
                censored_at_RF=1000 if row["status"]=="retained" else "",wall_seconds=row["wall_seconds"],nfev=row["nfev"],
                final_x=row["final_state"][0],final_y=row["final_state"][1],final_vx_tau=row["final_state"][2],final_vy_tau=row["final_state"][3],
                hidden_exit=row["hidden_exit"],backend="compiled_DOP853_dense",field_sha256=cfg["field_sha256"],config_sha256=row["config_sha256"]))
            rows.append(row)
        bycase[cid]=rows
        key=(mode["p"],mode["n"],mode["beta"])
        modelkeys[key]=cid
        retained=sum(r["status"]=="retained" for r in rows)
        unknown=sum(r["status"]=="numerical_error" for r in rows)
        blocked=np.array([int(r["energetic_class"])==1 for r in starts])
        accessible=np.array([int(r["energetic_class"])==-1 for r in starts])
        escaped=np.array([r["status"] in ("escaped","initial_exit") for r in rows])
        retained_mask=np.array([r["status"]=="retained" for r in rows])
        safe_times=[r["wall_seconds"] for r in rows if r["status"]=="retained"]
        summary.append(dict(case_id=cid,p=mode["p"],n=mode["n"],beta=mode["beta"],points=256,
            retained=retained,escaped=int(escaped.sum()),initial_exit=sum(r["status"]=="initial_exit" for r in rows),unresolved=unknown,
            S_RF_lower=retained/256,S_RF_upper=(retained+unknown)/256,blocked_centres=int(blocked.sum()),P_blocked_discrete=blocked.mean(),
            blocked_RF_escaped=int(np.count_nonzero(blocked&escaped)),accessible_RF_retained=int(np.count_nonzero(accessible&retained_mask)),
            total_kernel_wall_seconds=sum(r["wall_seconds"] for r in rows),
            retained_mean_kernel_seconds=float(np.mean(safe_times)) if safe_times else None,
            mean_kernel_seconds=float(np.mean([r["wall_seconds"] for r in rows])),
            statistical_scope="pilot_one_scramble_no_confirmatory_95CI"))
    if len(raw)!=5632 or radius_error>1e-8:
        raise RuntimeError("Pilot size or first-exit-coordinate check failed")
    write_csv("individual_outcomes.csv",raw)
    write_csv("case_summary.csv",summary)
    effects=[];transitions=[]
    pairs=((2,3),(2,4),(3,6),(4,8),(4,12),(6,12))
    for p,n in pairs:
        baseline=modelkeys[p,None,0.]
        a0=bycase[baseline]
        starts0=run.read_csv(OUT/f"cases/{baseline}/starts.csv")
        for beta in (.25,.65892,1.):
            mixed=modelkeys[p,n,beta]
            a1=bycase[mixed]
            starts1=run.read_csv(OUT/f"cases/{mixed}/starts.csv")
            rescued=lost=0
            for b,a,bs,ass in zip(a0,a1,starts0,starts1):
                if b["id"]!=a["id"] or b["seed"]!=a["seed"]:
                    raise RuntimeError("Paired starts are not identical centre IDs")
                retained0,retained1=b["status"]=="retained",a["status"]=="retained"
                known=b["status"]!="numerical_error" and a["status"]!="numerical_error"
                rescued+=known and not retained0 and retained1
                lost+=known and retained0 and not retained1
                transitions.append(dict(p=p,n=n,beta=beta,id=a["id"],seed=a["seed"],baseline_case_id=baseline,mixture_case_id=mixed,
                    status_baseline=b["status"],status_mixture=a["status"],rescued_RF=known and not retained0 and retained1,
                    lost_RF=known and retained0 and not retained1,blocked_baseline=int(bs["energetic_class"])==1,
                    blocked_mixture=int(ass["energetic_class"])==1))
            r0=sum(r["status"]=="retained" for r in a0);r1=sum(r["status"]=="retained" for r in a1)
            u0=sum(r["status"]=="numerical_error" for r in a0);u1=sum(r["status"]=="numerical_error" for r in a1)
            blocked0=sum(int(r["energetic_class"])==1 for r in starts0)
            blocked1=sum(int(r["energetic_class"])==1 for r in starts1)
            effects.append(dict(p=p,n=n,beta=beta,n_pairs=256,retained_baseline=r0,retained_mixture=r1,
                delta_RF_pp=100*(r1-r0)/256,delta_RF_lower_pp=100*(r1-r0-u0)/256,delta_RF_upper_pp=100*(r1+u1-r0)/256,
                rescued_RF=int(rescued),lost_RF=int(lost),delta_blocked_pp=100*(blocked1-blocked0)/256,
                baseline_case_id=baseline,mixture_case_id=mixed,replicates=1,CI="not_reported_one_scramble"))
    write_csv("paired_effects.csv",effects)
    write_csv("paired_ID_transitions.csv",transitions)
    executions=[run.read_json(p) for p in sorted(OUT.glob("execution_*.json"))]
    kernel_wall=sum(r["elapsed_wall_seconds"] for r in executions if r["new_jobs"])
    cpu=sum(r["process_CPU_seconds"] for r in executions if r["new_jobs"])
    jobwall=sum(r["wall_seconds"] for rows in bycase.values() for r in rows)
    parallel=jobwall/kernel_wall
    remaining=90112-5632
    empirical=kernel_wall*remaining/5632
    full_horizon=sum(r["retained_mean_kernel_seconds"]*3840 for r in summary if r["retained_mean_kernel_seconds"] is not None)/parallel
    performance=dict(new_pilot_jobs=sum(r["new_jobs"] for r in executions),integration_checkpoint_wall_seconds=kernel_wall,
        process_CPU_seconds=cpu,peak_working_set_bytes=max(r["peak_working_set_bytes"] or 0 for r in executions),
        workers=4,effective_kernel_parallelism=parallel,logical_CPUs=executions[-1]["logical_CPUs"],
        remaining_main_RF_jobs=remaining,remaining_empirical_wall_seconds=empirical,
        remaining_all_full_horizon_wall_seconds=full_horizon,recommended_workers=4,
        caveat="same machine/backend/cap and order mix; g=.5 and eta=.25 costs not directly measured; controls/M3/setup/I/O variation additional")
    run.atomic_json(ANALYSIS/"performance.json",performance)
    controls=run.read_json(OUT/"controls/audit.json") if (OUT/"controls/audit.json").exists() else {"status":"NOT_RUN"}
    resolution=run.read_json(OUT/"sensitivity/audit.json") if (OUT/"sensitivity/audit.json").exists() else None
    validated_controls=controls["status"]=="PASS" or (resolution is not None and resolution["status"]=="PASS_RETENTION_WITH_TRAJECTORY_LIMITS")
    status="PASS_WITH_TRAJECTORY_LIMITS" if unresolved==0 and validated_controls and controls["status"]!="PASS" else "PASS" if unresolved==0 and validated_controls else "PARTIAL"
    audit=dict(status=status,stage="C",unique_cases=22,pilot_RF_outcomes=len(raw),
        retained=sum(r["status_rf"]=="retained" for r in raw),escaped=sum(r["status_rf"]=="escaped" for r in raw),
        initial_exit=sum(r["status_rf"]=="initial_exit" for r in raw),unresolved=unresolved,
        max_first_exit_radius_error=radius_error,preflight_status=preflight["status"],
        initial_control_status=controls["status"],sensitivity_resolution=resolution,
        negative_pilot_effects=[r for r in effects if r["delta_RF_pp"]<0],
        performance=performance,
        required_scope="RF force/launch/event/restart and one-scramble pilot only; full 4-scramble grid and M3 dynamics remain stage D",
        M3_dynamic_trajectories_run=0)
    audit["unique_control_outcomes"]=dict(
        compiled_cap64=len(list(OUT.glob("controls/cap64_checkpoints/*/outcomes/*.json"))),
        compiled_tight_profiles=len(list(OUT.glob("sensitivity/diagnostic/*/*/outcomes/*.json"))),
        independent_SciPy=len(list(OUT.glob("controls/scipy/*.json")))+len(list(OUT.glob("sensitivity/scipy_tight_*.json"))))
    audit["unique_control_outcomes"]["total"]=sum(audit["unique_control_outcomes"].values())
    run.atomic_json(ANALYSIS/"stage_C_audit.json",audit)
    if args.freeze_manifest:
        files=[p for p in OUT.rglob('*') if p.is_file() and p.name!="MANIFEST_SHA256_stage_C.json" and not p.name.endswith('.tmp')]
        files.extend([Path(__file__),ROOT/"tests/test_counterrotating_launch.py",ROOT/"tests/test_counterrotating_events.py"])
        files.extend(run.source_files())
        files.extend([ROOT/"scripts/pra_counterrotating_multipoles/validate_pilot_sensitivity.py",
                      ROOT/"scripts/pra_counterrotating_multipoles/RUN_PILOT.md"])
        manifest={p.relative_to(ROOT).as_posix():dict(sha256=run.sha(p),bytes=p.stat().st_size) for p in sorted(set(files))}
        run.atomic_json(OUT/"MANIFEST_SHA256_stage_C.json",manifest)
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
