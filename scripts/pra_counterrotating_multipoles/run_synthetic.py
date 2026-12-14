"""Stage D RF registry. Immutable starts, explicit C reuse, absorbing checkpoints.

Never writes into the A/B/C deliveries. Conditional groups require a saved
decision made from completed mandatory controls before they can be scheduled.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import math
import os
from pathlib import Path
import time
import numpy as np
import run_pilot as c

ROOT, BASE = c.ROOT, c.BASE
OUT = BASE / "synthetic"
GROUPS = {"synthetic_main", "strong_g2", "strong_cap64", "cap64_control",
          "fixed_lab_control", "phase_pilot", "phase_extension", "strong_g4_conditional"}


def frozen(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"Frozen D input changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def prepare():
    c.check_inputs()
    design = c.read_csv(BASE / "design.csv")
    canonical = {r["case_id"]: r["identity"] for r in c.read_json(BASE / "canonical_cases.json")}
    requests = [r for r in design if r["series"] in GROUPS]
    # C's outcome-triggered addendum is separate from the unchanged A registry.
    for row in design:
        if row["series"] != "synthetic_main":
            continue
        i = canonical[row["case_id"]]
        f, par = i["field"], i["params"]
        if f["p"] == 6 and f["beta"] in (0., .65892, 1.) and par["g_scale"] == 1 and par["eta"] == 1:
            ci = dict(i, max_step_RF=1/64)
            cid = "C_addendum_" + c.digest(ci)
            canonical[cid] = ci
            requests.append(dict(row, case_id=cid, series="C_addendum_cap64", max_step_RF=str(1/64)))
    templates = c.read_csv(BASE / "starts/synthetic_unit_disk.csv")
    pilot = c.read_json(c.OUT / "preflight.json")["cases"]
    old_by_mode = {}
    for row in pilot:
        cfg = c.read_json(c.OUT / f"cases/{row['case_id']}/config.json")
        old_by_mode[c.digest(cfg["mode"])] = (row["case_id"], cfg)
    cases = []
    for cid in sorted({r["case_id"] for r in requests}):
        requested = [r for r in requests if r["case_id"] == cid]
        i = canonical[cid]; f, par = i["field"], i["params"]
        rep = int(requested[0]["replicate"])
        mode = dict(p=f["p"], n=f["n"], beta=f["beta"], g=par["g"],
                    phase_rad=i["phase_rad"], eta=par["eta"])
        model = c.ideal_model(mode["p"], mode["n"], mode["beta"], mode["g"], phase_rad=mode["phase_rad"])
        groups = sorted({r["series"] for r in requested})
        if cid in {r["case_id"] for r in pilot}:
            folder = c.OUT / f"cases/{cid}"
            cases.append(dict(case_id=cid, folder=folder.relative_to(ROOT).as_posix(), groups=groups,
                              reused_C_case=True, outcome_overrides={}, identity=i, replicate=rep))
            continue
        rows = []
        for r in templates:
            if int(r["replicate"]) != rep:
                continue
            direct = np.array([float(r["x_R"]), float(r["y_R"]),
                               par["g"]*math.sqrt(par["eta"])*float(r["vx_unit"]),
                               par["g"]*math.sqrt(par["eta"])*float(r["vy_unit"])])
            if i["launch_protocol"] == "fixed_centre":
                centre = direct
                lab, info = c.centre_to_lab(model, centre, 0.)
                inverse = c.lab_to_centre(model, lab, 0.)
            else:
                lab = direct
                inverse = c.lab_to_centre(model, lab, 0.)
                centre = inverse.centre_state
                info = {}
            valid = inverse.status == "converged" and centre is not None
            margin = float(c.energy_margin(mode["p"], mode["n"] or mode["p"]+1,
                                           mode["beta"], centre[:2], centre[2:]/par["g"])) if valid and np.linalg.norm(centre[:2]) <= 1 else None
            rows.append(dict(id=int(r["id"]), replicate=rep, seed=int(r["seed"]),
                centre_x=centre[0] if valid else "", centre_y=centre[1] if valid else "",
                centre_vx_tau=centre[2] if valid else "", centre_vy_tau=centre[3] if valid else "",
                lab_x=lab[0], lab_y=lab[1], lab_vx_tau=lab[2], lab_vy_tau=lab[3],
                margin_Estar=margin if margin is not None else "",
                energetic_class=int(c.classify_margin(margin)) if margin is not None else 0,
                inverse_status=inverse.status, inverse_position_residual=inverse.residual_position,
                inverse_velocity_residual=inverse.residual_velocity))
        data = c.csv_data(rows)
        field = dict(cosine_real=model.cosine.real.tolist(), cosine_imag=model.cosine.imag.tolist(),
                     sine_real=model.sine.real.tolist(), sine_imag=model.sine.imag.tolist(),
                     coupling=model.coupling, aperture_rho=model.aperture_rho, phase_rad=model.phase_rad)
        cfg = dict(schema_version=1, frozen_case_id=cid, mode=mode, field=field,
                   field_sha256=hashlib.sha256(c.packed(model).tobytes()).hexdigest(),
                   starts_sha256=hashlib.sha256(data).hexdigest(),
                   source_sha256={str(Path(__file__).relative_to(ROOT)).replace('\\','/'):c.sha(Path(__file__))},
                   start_RF=0., horizon_RF=1000., rtol=i["rtol"], atol=i["atol"],
                   max_step_RF=i["max_step_RF"], segment_endpoints_RF=[250.,500.,750.,1000.],
                   launch_protocol=i["launch_protocol"], points=256,
                   event="unchanged production Bernstein dense outward first exit",
                   velocity_unit="R*Omega",time_unit="RF_periods")
        folder = OUT / f"cases/{cid}"
        frozen(folder / "config.json", c.encode(cfg)); frozen(folder / "starts.csv", data)
        overrides = {}
        # C cap64 controls used the same field, IDs, physical starts and profile.
        old = old_by_mode.get(c.digest(mode)) if rep == 0 and i["launch_protocol"] == "fixed_centre" and i["max_step_RF"] == 1/64 else None
        if old:
            oldid, oldcfg = old
            oldstarts = {int(r["id"]):r for r in c.read_csv(c.OUT / f"cases/{oldid}/starts.csv")}
            for r in rows:
                path = c.OUT / f"controls/cap64_checkpoints/{oldid}/outcomes/{r['id']:04d}.json"
                if path.exists():
                    saved = c.read_json(path)
                    if saved["config_sha256"] != c.digest(dict(oldcfg, max_step_RF=1/64)):
                        raise RuntimeError("C cap64 configuration mismatch")
                    for key in ("lab_x","lab_y","lab_vx_tau","lab_vy_tau"):
                        if float(r[key]) != float(oldstarts[r["id"]][key]):
                            raise RuntimeError("C cap64 physical launch mismatch")
                    overrides[str(r["id"])] = dict(path=path.relative_to(ROOT).as_posix(), sha256=c.sha(path))
        cases.append(dict(case_id=cid,folder=folder.relative_to(ROOT).as_posix(),groups=groups,
                          reused_C_case=False,outcome_overrides=overrides,identity=i,replicate=rep))
    registry = dict(schema_version=1, cases=cases, requests=requests,
        source_sha256=c.sha(Path(__file__)),stage_C_manifest_sha256=c.sha(c.OUT / "MANIFEST_SHA256_stage_C.json"),
        conditional_rule="phase extension if any pilot phase-vs-zero |difference| >=1 pp or unknown; g4 only if g2 has no >1 pp blocked-exit degradation beyond cap sensitivity",
        defaults=["synthetic_main","strong_g2","strong_cap64","cap64_control","fixed_lab_control","phase_pilot","C_addendum_cap64"])
    frozen(OUT / "registry.json", c.encode(registry))
    print(c.encode(dict(unique_cases=len(cases),by_group={g:sum(256 for x in cases if g in x['groups']) for g in sorted(GROUPS|{'C_addendum_cap64'})},
        reused_primary=sum(256 for x in cases if x['reused_C_case']), reused_controls=sum(len(x['outcome_overrides']) for x in cases))).decode())


def load():
    registry = c.read_json(OUT / "registry.json")
    if registry["source_sha256"] != c.sha(Path(__file__)):
        raise RuntimeError("D runner changed since freeze")
    if registry["stage_C_manifest_sha256"] != c.sha(c.OUT / "MANIFEST_SHA256_stage_C.json"):
        raise RuntimeError("C manifest changed")
    return registry


def case_data(case):
    folder = ROOT / case["folder"]
    cfg = c.read_json(folder / "config.json")
    if c.sha(folder / "starts.csv") != cfg["starts_sha256"]:
        raise RuntimeError("D starts changed")
    m = cfg["mode"]
    return cfg, c.ideal_model(m["p"],m["n"],m["beta"],m["g"],phase_rad=m["phase_rad"]), c.read_csv(folder / "starts.csv")


def outcome(case, identifier):
    override = case["outcome_overrides"].get(str(identifier))
    path = ROOT / override["path"] if override else ROOT / case["folder"] / f"outcomes/{identifier:04d}.json"
    if override and c.sha(path) != override["sha256"]:
        raise RuntimeError("Reused C outcome changed")
    return c.read_json(path)


def run(groups, workers=4):
    registry = load()
    groups = set(groups or registry["defaults"])
    for group in groups & {"phase_extension","strong_g4_conditional"}:
        decision = c.read_json(OUT / f"decisions/{group}.json")
        if not decision["run"]:
            raise RuntimeError(f"Conditional group not authorized by design gate: {group}")
    c.library()  # Serial ctypes signatures before submitting worker threads.
    jobs = []
    for case in registry["cases"]:
        if not groups.intersection(case["groups"]) or case["reused_C_case"]:
            continue
        cfg, model, starts = case_data(case)
        folder = ROOT / case["folder"]
        for r in starts:
            identifier=int(r["id"])
            if str(identifier) in case["outcome_overrides"] or c.terminal(folder / f"outcomes/{identifier:04d}.json",1000.):
                continue
            jobs.append((folder,case["case_id"],cfg,model,r))
    began, cpu = time.perf_counter(), time.process_time()
    finished=0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(c.run_job,*job) for job in jobs]
        for future in as_completed(futures):
            future.result(); finished+=1
            if finished % 512 == 0 or finished == len(jobs):
                receipt=dict(finished_new=finished,scheduled=len(jobs),groups=sorted(groups),
                             elapsed_seconds=time.perf_counter()-began,workers=workers,PID=os.getpid())
                c.atomic_json(OUT / "progress_RF.json", receipt)
                print(c.encode(receipt).decode(),flush=True)
    receipt=dict(groups=sorted(groups),new_jobs=finished,wall_seconds=time.perf_counter()-began,
                 CPU_seconds=time.process_time()-cpu,workers=workers,source_sha256=c.sha(Path(__file__)))
    number=len(list(OUT.glob("execution_RF_*.json")))+1
    c.atomic_json(OUT / f"execution_RF_{number:03d}.json",receipt)
    print(c.encode(receipt).decode(),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--run",action="store_true"); parser.add_argument("--groups",nargs="*")
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.prepare: prepare()
    if args.run: run(args.groups,args.workers)
