"""Preserve and resolve stage-C temporal sensitivity without changing the pilot inputs.

Expands only the flagged panels to all 256 original IDs at T/64; tightens
only the flagged diagnostic IDs. All original cap16 results remain primary.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np

import run_pilot as run

OUT=run.OUT/"sensitivity"


def main():
    _,cases=run.load_cases()
    lookup={cid:(cfg,model,starts) for cid,cfg,model,starts in cases}
    controls=run.read_json(run.OUT/"controls/audit.json")
    flagged=controls["discrepancies"]
    if not flagged:
        raise RuntimeError("No flagged cases require sensitivity expansion")
    case_ids=sorted({r["case_id"] for r in flagged})
    OUT.mkdir(exist_ok=True)
    design=dict(flagged_cases=case_ids,flagged_IDs=[dict(case_id=r["case_id"],id=r["id"]) for r in flagged],
                full_panel_profiles=[dict(max_step_RF=1/64,rtol=2e-10,atol=2e-12)],
                diagnostic_profiles=["cap128_base","cap16_tight","cap64_tight","cap128_tight","cap64_tighter"],
                source_sha256=run.sha(Path(__file__)),selection="triggered by saved initial cap64 diagnostics; no primary results replaced")
    path=OUT/"design.json"
    if path.exists() and run.read_json(path)!=design:
        previous=run.read_json(path)
        if {k:v for k,v in previous.items() if k!="source_sha256"}!={k:v for k,v in design.items() if k!="source_sha256"}:
            raise RuntimeError("Sensitivity design changed; use a new version")
        snapshot=OUT/"source_before_dll_prewarm.py"
        if not snapshot.exists() or run.sha(snapshot)!=previous["source_sha256"]:
            raise RuntimeError("Previous diagnostic source snapshot is missing")
        amendment=dict(previous_source_sha256=previous["source_sha256"],current_source_sha256=design["source_sha256"],
            reason="Initialize ctypes DLL signatures on the calling thread before submitting workers; no field/start/solver setting changed",
            original_source_snapshot=snapshot.name,pilot_primary_data_unchanged=True)
        amendment_path=OUT/"execution_source_amendment.json"
        if amendment_path.exists() and run.read_json(amendment_path)!=amendment:
            raise RuntimeError("Further diagnostic code changes need a new version")
        run.atomic_json(amendment_path,amendment)
    elif not path.exists():
        run.atomic_json(path,design)
    # The historical ctypes loader assigns its global handle before signatures.
    # Production pilot already warms it serially; do the same for this diagnostic.
    run.library()
    began=time.perf_counter()
    jobs=[]
    for cid in case_ids:
        cfg,model,starts=lookup[cid]
        cfg64=dict(cfg,max_step_RF=1/64)
        for start in starts:
            jobs.append((run.OUT/f"controls/cap64_checkpoints/{cid}",cid,cfg64,model,start))
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda job:run.run_job(*job),jobs))
    panels=[]
    for cid in case_ids:
        primary=[run.read_json(run.OUT/f"cases/{cid}/outcomes/{i:04d}.json") for i in range(256)]
        refined=[run.read_json(run.OUT/f"controls/cap64_checkpoints/{cid}/outcomes/{i:04d}.json") for i in range(256)]
        retained16=sum(r["status"]=="retained" for r in primary)
        retained64=sum(r["status"]=="retained" for r in refined)
        panels.append(dict(case_id=cid,mode=lookup[cid][0]["mode"],points=256,
            retained_cap16=retained16,retained_cap64=retained64,net_difference_pp=100*(retained64-retained16)/256,
            status_disagreements=sum(a["status"]!=b["status"] for a,b in zip(primary,refined)),
            numerical_errors=sum(r["status"]=="numerical_error" for r in primary+refined)))
    profiles=dict(cap128_base=(128,2e-10,2e-12),cap16_tight=(16,2e-12,2e-14),
                  cap64_tight=(64,2e-12,2e-14),cap128_tight=(128,2e-12,2e-14),cap64_tighter=(64,2e-13,2e-15))
    diagnostics=[]
    for flagged_row in flagged:
        cid,identifier=flagged_row["case_id"],flagged_row["id"]
        cfg,model,starts=lookup[cid]
        records={"cap16_base":run.read_json(run.OUT/f"cases/{cid}/outcomes/{identifier:04d}.json"),
                 "cap64_base":run.read_json(run.OUT/f"controls/cap64_checkpoints/{cid}/outcomes/{identifier:04d}.json")}
        for name,(cap,rtol,atol) in profiles.items():
            refined_cfg=dict(cfg,max_step_RF=1/cap,rtol=rtol,atol=atol)
            records[name]=run.run_job(OUT/f"diagnostic/{name}/{cid}",cid,refined_cfg,model,starts[identifier])
        m=cfg["mode"]
        def rhs(tau,state):
            xy=state[:2];norm=np.linalg.norm(xy)
            if norm>1:
                xy=xy/norm
            return np.r_[state[2:],run.polar_reference_acceleration(m["p"],m["n"],m["beta"],m["g"],xy,tau,m["phase_rad"])]
        refpath=OUT/f"scipy_tight_{cid}_{identifier:04d}.json"
        if refpath.exists():
            ref=run.read_json(refpath)
        else:
            initial=[float(starts[identifier][k]) for k in ("lab_x","lab_y","lab_vx_tau","lab_vy_tau")]
            ref=run.reference_segment(model,initial,0.,1000.,rhs=rhs,max_step_RF=1/64,rtol=2e-12,atol=2e-14)
            run.atomic_json(refpath,ref)
        for name,r in records.items():
            diagnostics.append(dict(case_id=cid,id=identifier,profile=name,status=r["status"],first_exit_RF=r["first_exit_RF"],
                state_difference_from_tight_SciPy=float(np.max(abs(np.array(r["final_state"])-ref["final_state"]))),
                exit_difference_from_tight_SciPy_RF=abs(r["first_exit_RF"]-ref["first_exit_RF"]) if r["first_exit_RF"] is not None and ref["first_exit_RF"] is not None else None,
                reference_status=ref["status"],reference_exit_RF=ref["first_exit_RF"]))
        print(json.dumps(dict(diagnostic_completed=len(diagnostics)//7,total=len(flagged))),flush=True)
    run.OUT.joinpath("sensitivity/diagnostic_comparisons.csv").write_bytes(run.csv_data(diagnostics))
    stable=all(abs(p["net_difference_pp"])<=1 and p["numerical_errors"]==0 for p in panels)
    statuses=all(r["status"]==r["reference_status"] for r in diagnostics)
    result=dict(status="PASS_RETENTION_WITH_TRAJECTORY_LIMITS" if stable and statuses else "REVIEW_REQUIRED",
                expanded_panels=panels,full_panel_cap64_outcomes=256*len(panels),
                flagged_diagnostic_IDs=len(flagged),additional_tight_profile_outcomes=len(flagged)*len(profiles),
                additional_independent_tight_SciPy=len(flagged),all_diagnostic_statuses_match=statuses,
                elapsed_seconds=time.perf_counter()-began,
                max_full_panel_net_difference_pp=max(abs(p["net_difference_pp"]) for p in panels),
                trajectory_claim="cap16 individual phase-space endpoints are not generally converged; numerical retention checked separately",
                scope="outcome-enriched numerical sensitivity on the same starts; no new independent scramble and no chaos claim")
    run.atomic_json(OUT/"audit.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
