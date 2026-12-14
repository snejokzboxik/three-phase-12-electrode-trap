"""Freeze/check V5 stage A. Generates inputs and registries; never integrates RF/FEM.

Run with --freeze --source-tz PATH once, then --check. A changed freeze must use
a new output directory; this command never overwrites an existing frozen file.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/pra_counterrotating_multipoles/v5"
LONG = "outputs/long_time_confinement/v1"
GEO = "outputs/geometry_mechanism"
BASELINE = "b4e6a340da74309a671ec547eb431ef423170187"
MASTER = "bbacf08da40b31d590ef64480108cf881310e035"
BRANCH = "research/pra-counterrotating-multipoles"
TZ_SHA = "f4a5209d4eaf271124d02f82c004e0ec8493ef1d214fa0ce8c2dc560b722e404"
PAIRS = ((2, 3), (2, 4), (3, 6), (4, 8), (4, 12), (6, 12))
BETAS = (0., .25, .65892, 1.)
CHARGE = 1.602176634e-19
MASS = 100000 * 1.66053906660e-27
OMEGA = 2 * math.pi * 100000
RADIUS = .008
RHO_I = 7.5 / 8


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def digest(value) -> str:
    return sha(json.dumps(value, sort_keys=True, separators=(",", ":"),
                          allow_nan=False).encode())


def csv_bytes(rows) -> bytes:
    if not rows:
        raise ValueError("Empty registry")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def git(*args):
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={ROOT.as_posix()}", *args],
        cwd=ROOT, text=True, encoding="utf-8").strip()


def safe_relative(root: Path, relative: str) -> Path:
    if Path(relative).is_absolute() or "\\" in relative:
        raise ValueError(f"Not a portable relative path: {relative}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path outside root: {relative}")
    return path


def seed_registry():
    rows = []
    for k in range(12):
        rows.append(dict(seed_set="legacy" if k < 8 else "v3_holdout",
                         replicate=k if k < 8 else k - 8,
                         seed=121112 + 104729*k, points=256,
                         disposition="existing", reference=f"legacy_formula_k={k}"))
    for k in range(4):
        rows.append(dict(seed_set="synthetic", replicate=k,
                         seed=20261201 + 104729*k, points=256,
                         disposition="frozen_new", reference="V5 section 2.1"))
    for k in range(12):
        rows.append(dict(seed_set="ablation_new", replicate=k+4,
                         seed=20261205 + 104729*k, points=256,
                         disposition="frozen_new", reference="V5 independent replication"))
    if len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Seed collision between independent replicates")
    return rows


def make_starts(seeds):
    synthetic, ablation = [], []
    old = np.loadtxt(ROOT / LONG / "source_archive/starts_p8.csv", delimiter=",", skiprows=1)
    max_error = 0.
    for row in seeds:
        if row["seed_set"] == "v3_holdout":
            continue
        points = qmc.Sobol(d=4, scramble=True, seed=row["seed"]).random_base2(8)
        r = RHO_I * np.sqrt(points[:, 0])
        angle, va = 2*np.pi*points[:, 1], 2*np.pi*points[:, 3]
        speed = np.sqrt(points[:, 2])
        xy = np.column_stack((r*np.cos(angle), r*np.sin(angle)))
        vv = np.column_stack((speed*np.cos(va), speed*np.sin(va)))
        rep = row["replicate"]
        if row["seed_set"] == "synthetic":
            for i, (q, x, v) in enumerate(zip(points, xy, vv)):
                synthetic.append(dict(id=rep*256+i, replicate=rep, sample_index=i,
                                      seed=row["seed"], q1=q[0], q2=q[1], q3=q[2], q4=q[3],
                                      x_R=x[0], y_R=x[1], vx_unit=v[0], vy_unit=v[1]))
        else:
            state = np.column_stack((xy, vv * math.sqrt(10*CHARGE/(MASS*(RADIUS*OMEGA)**2))))
            if row["seed_set"] == "legacy":
                max_error = max(max_error, float(np.max(abs(state-old[rep*256:(rep+1)*256]))))
                if rep >= 4:
                    continue
                # Preserve actual historical bytes/numbers for existing IDs.
                state = old[rep*256:(rep+1)*256]
            for i, v in enumerate(state):
                ablation.append(dict(id=rep*256+i, replicate=rep, sample_index=i,
                                     seed=row["seed"], x_R=v[0], y_R=v[1],
                                     vx_Romega=v[2], vy_Romega=v[3],
                                     disposition="existing" if rep < 4 else "frozen_new"))
    if max_error > 2e-14:
        raise ValueError(f"Historical Sobol mapping disagrees: {max_error}")
    return synthetic, ablation, max_error


def fields_and_series():
    fields, series = {}, []
    for mesh in (50, 35):
        path = f"outputs/abc_validation/direct_fem_validation/v2/h{mesh}_P4/diagnostic_N48.json"
        data = read_json(path)
        c = np.array(data["cosine_real"]) + 1j*np.array(data["cosine_imag"])
        s = np.array(data["sine_real"]) + 1j*np.array(data["sine_imag"])
        for scheme in "RS":
            for variant in ("n4", "n4n8", "full", "no8"):
                cc, ss = c.copy() if scheme == "R" else np.zeros_like(c), s.copy()
                keep = ([4] if variant == "n4" else [4, 8] if variant == "n4n8" else
                        [n for n in range(len(c)) if variant != "no8" or n != 8])
                mask = np.ones(len(c), bool)
                mask[keep] = False
                cc[mask], ss[mask] = 0, 0
                key = f"P4_h{mesh}_{scheme}_{variant}"
                fields[key] = dict(source=path, source_sha256=sha((ROOT/path).read_bytes()),
                                   mesh_um=mesh, degree=4, cutoff=48, scheme=scheme, variant=variant,
                                   representation="full_complex_FEM_quadratures_masked_only_by_variant",
                                   reference_radius_m=data["reference_radius_m"],
                                   packed_complex_sha256=sha(np.r_[cc, ss].tobytes()),
                                   cosine_real=cc.real.tolist(), cosine_imag=cc.imag.tolist(),
                                   sine_real=ss.real.tolist(), sine_imag=ss.imag.tolist())
        path_d = f"outputs/octupole_comparison_home/confinement_maps_v11/fields/h{mesh}_P4_C/reconstruction_N48_C.json"
        data_d = read_json(path_d)
        cd = np.array(data_d["cosine_real"])+1j*np.array(data_d["cosine_imag"])
        sd = np.array(data_d["sine_real"])+1j*np.array(data_d["sine_imag"])
        fields[f"P4_h{mesh}_D_full"] = dict(source=path_d,source_sha256=sha((ROOT/path_d).read_bytes()),
            mesh_um=mesh,degree=4,cutoff=48,scheme="D",variant="full",
            representation="independent_alternating_sign_FEM_not_modified_octupole",
            reference_radius_m=data_d["reference_radius_m"],packed_complex_sha256=sha(np.r_[cd,sd].tobytes()),
            cosine_real=cd.real.tolist(),cosine_imag=cd.imag.tolist(),sine_real=sd.real.tolist(),sine_imag=sd.imag.tolist())
    c4 = abs(complex(fields["P4_h50_R_full"]["sine_real"][4],
                     fields["P4_h50_R_full"]["sine_imag"][4]))
    for study in ("ablation_h50_cap16_N1000", "matched_h50_cap16_N100000",
                  "validation_h35_cap16_N100000", "validation_h50_cap64_N100000",
                  "coupling_h50_cap16_N1000"):
        path = f"{LONG}/individual_outcomes/{study}.csv"
        rows, config = read_csv(path), read_json(f"{LONG}/{study}/config.json")
        expected_config_hash=sha(json.dumps(config,sort_keys=True).encode())
        for r in rows:
            if r["config_hash"]!=expected_config_hash:
                raise ValueError(f"Outcome/config mismatch: {path}")
            if int(r["replicate"])!=int(r["id"])//256:
                raise ValueError(f"Outcome replicate/ID mismatch: {path}")
            if r["status"] not in ("retained","escaped","numerical_error"):
                raise ValueError(f"Unknown outcome status: {path}")
            if r["status"]=="retained" and not math.isclose(float(r["censored_at_RF"]),config["horizon_RF"],rel_tol=0,abs_tol=1e-7):
                raise ValueError(f"Premature censoring: {path}")
            if r["status"]=="escaped" and not (0<=float(r["first_exit_RF"])<=config["horizon_RF"]):
                raise ValueError(f"Exit outside horizon: {path}")
        groups = sorted({(r["scheme"], r["variant"]) for r in rows})
        for scheme, variant in groups:
            group = [r for r in rows if (r["scheme"], r["variant"]) == (scheme, variant)]
            ids = [int(r["id"]) for r in group]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate ID: {study}/{scheme}/{variant}")
            field_id = f"P4_h{config['mesh']}_{scheme}_{variant}"
            record = dict(series_id=f"{study}:{scheme}:{variant}", source=path,
                          config_path=f"{LONG}/{study}/config.json", backend="compiled_DOP853",
                          event_method="dense_first_exit_whole_accepted_step",
                          field_id=field_id if field_id in fields else "see_original_config",
                          field_representation="full_complex", launch_protocol="fixed_lab",
                          phase_rad=0., horizon_RF=config["horizon_RF"], points=len(ids),
                          max_step_RF=config["max_step_RF"], rtol=config["rtol"], atol=config["atol"],
                          counts={status:sum(r["status"] == status for r in group)
                                  for status in sorted({r["status"] for r in group})},
                          id_sha256=digest(sorted(ids)),
                          reuse="requires_all_identity_checks_in_reuse_policy")
            if scheme in "RS" and field_id in fields:
                record["voltage_V"] = config["models"][scheme]["voltage_V"]
                record["coupling"] = config["models"][scheme]["coupling"]
            series.append(record)
    series.extend([
        dict(series_id="V3_RF", source=f"{GEO}/geometry_v3/summary.json",
             backend="see_per_file_registry", field_representation="symmetry_projected_P4_or_MFS",
             launch_protocol="fixed_lab", points=406528,
             reuse="method_control_only_for_full_complex_production"),
        dict(series_id="V2_MFS_17_geometries", source=f"{GEO}/geometry_mechanism_v2/geometry_summary.csv",
             backend="Yoshida_endpoint", field_representation="MFS",
             reuse="archival_curve_only_not_new_FEM_validation"),
        dict(series_id="V2_M2_M3", source=f"{GEO}/geometry_mechanism_v2/avg_h0.25_28_35.csv",
             backend="averaged_reconstruction", field_representation="symmetry_projected",
             reuse="diagnostic_only_pending_dense_lab_event_validation"),
        dict(series_id="Yoshida32_long_archive", source=f"{LONG}/source_archive",
             backend="Yoshida32_endpoint", field_representation="see_archive",
             reuse="separate_method_not_an_independent_scramble"),
    ])
    return fields, series, c4


def select_map_nodes():
    contrasts = read_csv(f"{GEO}/geometry_v3/map_paired_R_minus_S.csv")
    scans = {int(r["case"]):r for r in read_csv(f"{GEO}/geometry_v3/scan_summary.csv")}
    selected = {}
    def add(row, reason):
        selected.setdefault(int(row["case_R"]), dict(row=row, reasons=[]))["reasons"].append(reason)
    for energy in (.5, 1., 2.5, 5.):
        subset = sorted([r for r in contrasts if float(r["Emax_eV"]) == energy],
                        key=lambda r:int(r["case_R"]))
        add(min(subset, key=lambda r:float(r["delta_pp"])), f"min_delta_E{energy}")
        add(max(subset, key=lambda r:float(r["delta_pp"])), f"max_delta_E{energy}")
        add(max(subset, key=lambda r:float(scans[int(r["case_R"])]["fraction"])), f"max_R_E{energy}")
        if energy in (.5, 5.):
            add(min(subset, key=lambda r:float(r["lambda_"])), f"low_lambda_E{energy}")
            add(max(subset, key=lambda r:float(r["lambda_"])), f"high_lambda_E{energy}")
    ordered = sorted(contrasts, key=lambda r:(float(r["Emax_eV"]), float(r["lambda_"])))
    for a, b in zip(ordered, ordered[1:]):
        if a["Emax_eV"] == b["Emax_eV"] and float(scans[int(b["case_R"])]["fraction"]) < float(scans[int(a["case_R"])]["fraction"]):
            add(b, "first_R_decline_sorted_by_energy_then_lambda")
            break
    result = []
    for key, entry in sorted(selected.items()):
        r = entry["row"]
        result.append(dict(node=f"V3_{key}", case_R=key, case_S=int(r["case_S"]),
                           lambda_=float(r["lambda_"]), Emax_eV=float(r["Emax_eV"]),
                           selection_reasons=";".join(entry["reasons"]),
                           source="V3_projected_Yoshida64", target="production_full_complex_DOP853"))
    return result


def make_design(seeds, fields, g_ref, templates=None):
    requests, unique, pilot = [], {}, []
    seedmap = {(r["seed_set"],r["replicate"]):r["seed"] for r in seeds}
    dll_sha = sha((ROOT/"outputs/article_control_study/v6/build/dop853_n48.dll").read_bytes())

    def add(series, field, launch, reps=range(4), phase=0., cap=16,
            requirement="mandatory", backend="compiled_DOP853", display_pair=None, **params):
        for rep in reps:
            seed_set = ("synthetic" if launch in ("fixed_centre", "synthetic_fixed_lab") else
                        "legacy" if rep < 4 else "ablation_new")
            physical = dict(field=field, launch_protocol=launch, params=params,
                            phase_rad=phase, seed=seedmap[seed_set,rep], points=256,
                            sample_power=8, start_RF=0., horizon_RF=1000,
                            normalization=dict(charge_C=CHARGE,mass_kg=MASS,Omega_rad_s=OMEGA,
                                               R_ap_m=RADIUS,rho_i=RHO_I,g_ref=g_ref,
                                               state_velocity_unit="R*Omega",time_unit="tau=Omega*t"),
                            backend=backend, backend_sha256=dll_sha if backend == "compiled_DOP853" else "pending_stage_C",
                            rtol=2e-10, atol=2e-12, max_step_RF=1/cap,
                            event_method="dense_lab_first_exit" if backend == "compiled_DOP853" else "pending_dense_reconstruction")
            if templates is not None:
                family="synthetic" if seed_set=="synthetic" else "ablation_lab"
                physical["start_template_sha256"]=templates[family,rep]
            case_id = digest(physical)
            unique.setdefault(case_id, dict(case_id=case_id, identity=physical,
                                           readiness="NOT_RUN_requires_theory_adapter_event_gates"))
            row = dict(request_id=f"{series}_{len(requests):05d}", series=series,
                       case_id=case_id, replicate=rep, seed_set=seed_set,
                       seed=seedmap[seed_set,rep], points=256, launch_protocol=launch,
                       requirement=requirement, field_spec_sha256=digest(field),
                       field_status="materialized" if "existing_field_id" in field else "planned",
                       requested_p=display_pair[0] if display_pair else "",
                       requested_n=display_pair[1] if display_pair else "",
                       parameters_json=json.dumps(params,sort_keys=True), phase_rad=phase,
                       backend=backend, max_step_RF=1/cap)
            requests.append(row)
            return_value = case_id
            if series == "synthetic_main" and params["g_scale"] == 1 and params["eta"] == 1 and rep == 0:
                pilot.append(dict(request_id=row["request_id"],case_id=case_id,points=256))
        return return_value

    def synthetic(series,p,n,beta,g_scale,eta,**kwargs):
        field = dict(kind="ideal_prescribed_two_helicities", p=p,
                     n=n if beta else None, beta=beta, phi_p_rad=math.pi/2,
                     phi_n_rad=-math.pi/2 if beta else None,
                     convention="C_p=i/p,S_p=1/p;C_n=-i*beta/n,S_n=beta/n;coupling=g")
        return add(series,field,kwargs.pop("launch","fixed_centre"),
                   g=g_ref*g_scale,g_scale=g_scale,eta=eta,display_pair=(p,n),**kwargs)

    for p,n in PAIRS:
        for beta in BETAS:
            for scale in (.5,1.):
                for eta in (.25,1.):
                    synthetic("synthetic_main",p,n,beta,scale,eta)
    for p,n in ((2,4),(4,8),(4,12)):
        for beta in (0.,.65892,1.):
            synthetic("strong_g2",p,n,beta,2.,1.)
            synthetic("strong_g4_conditional",p,n,beta,4.,1.,requirement="conditional_no_degradation_at_g2")
        for beta in (0.,.65892):
            synthetic("fixed_lab_control",p,n,beta,1.,1.,launch="synthetic_fixed_lab")
            synthetic("cap64_control",p,n,beta,1.,1.,cap=64)
        synthetic("strong_cap64",p,n,.65892,2.,1.,cap=64)
    for p,n in ((2,4),(4,8)):
        for phase in (0.,math.pi/2,math.pi,3*math.pi/2):
            synthetic("phase_pilot",p,n,.65892,1.,1.,phase=phase,reps=range(1))
            synthetic("phase_extension",p,n,.65892,1.,1.,phase=phase,reps=range(1,4),
                      requirement="conditional_phase_difference_in_pilot")
    for scheme in "RS":
        for variant in ("n4","n4n8","full","no8"):
            key = f"P4_h50_{scheme}_{variant}"
            field = dict(existing_field_id=key, payload_sha256=fields[key]["packed_complex_sha256"])
            add("ablation_16_replicates",field,"fixed_lab",reps=range(16),
                voltage_V=250. if scheme == "R" else 250*math.sqrt(2),mesh_um=50,
                Emax_eV=5.)
            if variant in ("n4","full"):
                for pos in (False,True):
                    for vel in (False,True):
                        for event in (False,True):
                            add("M3_ablations",field,"fixed_lab",backend="averaged_diagnostic",
                                correction_position=pos,correction_velocity=vel,
                                reconstructed_lab_event=event,voltage_V=250. if scheme == "R" else 250*math.sqrt(2),
                                mesh_um=50,Emax_eV=5.)
    for rod in (.3,.6,1.5,1.9):
        for mesh in (50,35):
            for scheme in "RS":
                # h50 sets voltage; h35 uses exactly the same geometry-specific value.
                field = dict(kind="FEM_P4",rod_radius_mm=rod,mesh_um=mesh,
                             cutoff=48,scheme=scheme,representation="full_complex",
                             voltage_reference_mesh_um=50,
                             voltage_rule="UR=250*c4_baseline_h50/c4_geometry_h50;US=sqrt2*UR",
                             voltage_status="known_baseline" if rod == 1.5 else "pending_FEM_h50",
                             fixed_voltage_between_meshes=True)
                add("FEM_geometry",field,"fixed_lab",rod_radius_mm=rod,Emax_eV=5.)
    nodes = select_map_nodes()
    for node in nodes:
        for scheme in "RS":
            key=f"P4_h50_{scheme}_full"
            add("map_production_control",dict(existing_field_id=key,payload_sha256=fields[key]["packed_complex_sha256"]),
                "fixed_lab",voltage_V=250*node["lambda_"]*(1 if scheme=="R" else math.sqrt(2)),
                Emax_eV=node["Emax_eV"],mesh_um=50)
    for scheme in "RSD":
        key=f"P4_h50_{scheme}_full"
        add("D_equal_voltage_conditional",dict(existing_field_id=key,payload_sha256=fields[key]["packed_complex_sha256"]),
            "fixed_lab",requirement="conditional_hardware_claim_in_manuscript",voltage_V=250.,Emax_eV=5.,mesh_um=50)
    return requests, list(unique.values()), pilot, nodes


def native_diagnostic_ids():
    outcomes=read_csv(f"{LONG}/individual_outcomes/ablation_h50_cap16_N1000.csv")
    margins=read_csv(f"{GEO}/geometry_mechanism_v2/energy_predictions.csv")
    selected=[]
    for scheme,margin_case in (("R",32),("S",33)):
        for rep in range(4):
            group=[r for r in outcomes if r["scheme"]==scheme and r["variant"]=="full" and int(r["replicate"])==rep]
            retained=min((r for r in group if r["status"]=="retained"),key=lambda r:int(r["id"]))
            early=min((r for r in group if r["status"]=="escaped"),key=lambda r:float(r["first_exit_RF"]))
            near=min((r for r in margins if int(r["case"])==margin_case and int(r["id"])//256==rep),
                     key=lambda r:(abs(float(r["margin401"])),int(r["id"])))
            for role,identifier,rod in (("ordinary_retained",int(retained["id"]),.3),
                                       ("early_exit",int(early["id"]),1.9),
                                       ("small_archival_M3_margin",int(near["id"]),1.5)):
                selected.append(dict(scheme=scheme,id=identifier,replicate=rep,rod_radius_mm=rod,
                    meshes_um="50;35",selection=role,lab_start_source=f"{LONG}/source_archive/starts_p8.csv",
                    outcome_source=f"{LONG}/individual_outcomes/ablation_h50_cap16_N1000.csv",
                    margin_source=f"{GEO}/geometry_mechanism_v2/energy_predictions.csv" if "margin" in role else "",
                    interpretation="outcome_enriched_diagnostic_not_population_estimate"))
    for scheme,identifier in (("R",2027),("S",318)):
        selected.append(dict(scheme=scheme,id=identifier,replicate=identifier//256,rod_radius_mm=1.5,
            meshes_um="50;35",selection="previously_disputed",lab_start_source=f"{LONG}/source_archive/starts_p8.csv",
            outcome_source=f"{LONG}/individual_outcomes/matched_h50_cap16_N100000.csv",margin_source="",
            interpretation="outcome_enriched_diagnostic_not_population_estimate"))
    return selected


def reuse_decisions(requests, runs, fields):
    identities={r["case_id"]:r["identity"] for r in runs}
    config=read_json(f"{LONG}/ablation_h50_cap16_N1000/config.json")
    if sha((ROOT/"scripts/run_long_time_confinement.py").read_bytes())!=config["source_sha256"]:
        raise ValueError("Historical runner source changed")
    for scheme in "RS":
        if fields[f"P4_h50_{scheme}_full"]["packed_complex_sha256"]!=config["models"][scheme]["field_sha256"]:
            raise ValueError("Historical field payload changed")
    decisions=[]
    for r in requests:
        identity=identities[r["case_id"]]
        field=identity["field"]
        approved=(r["series"]=="ablation_16_replicates" and r["replicate"]<4 and
                  identity["backend_sha256"]==config["dll_sha256"])
        decisions.append(dict(request_id=r["request_id"],case_id=r["case_id"],
            decision="reuse_verified_existing" if approved else "not_completed_by_stage_A",
            source=f"{LONG}/individual_outcomes/ablation_h50_cap16_N1000.csv" if approved else "",
            field_id=field.get("existing_field_id",""),replicate=r["replicate"],
            id_start=r["replicate"]*256 if approved else "",points=256,
            reason="full field/source/DLL/config/actual starts and complete ID slice checked" if approved else
                   "requires later gates; archive candidates must pass complete identity check"))
    return decisions


def requirements_matrix():
    data=[
        ("0","baseline, hashes, versions and source import","provenance.json;input_inventory.csv","A","frozen input hashes and original manifests","PASS"),
        ("1.1-1.4","derivation, minimax and energetic inclusion","theory/general_derivation.tex","B","identities plus degenerate-case proofs","PLANNED"),
        ("1.5","acceptance quadrature and discrete measure","theory/acceptance_integral.py","B","quadrature doubling <=1e-5","PLANNED"),
        ("2.1","six-pair core and pilot, no duplicate pure fields","design.csv;canonical_cases.json;pilot.csv","A/C/D","90112 core and 5632 pilot outcomes","DESIGN_FROZEN"),
        ("2.2","centre and lab launch kept distinct","starts/;configs/protocol.json","A/C","actual state inversion and Jacobian","DESIGN_FROZEN"),
        ("2.3-2.4","RF/M3 events, controls and status handling","design.csv;configs/protocol.json","C/D","cap64, hidden crossings, phase, bounds","DESIGN_FROZEN"),
        ("3.1","four FEM geometries; matched voltage uses h50","design.csv;native_diagnostic_ids.csv","A/E","mesh, cutoff, native and minimax controls","DESIGN_FROZEN"),
        ("3.2","independent paired replication","seeds.csv;starts/ablation_lab.csv;reuse_decisions.csv","A/F","fixed 16 replicas for every field","DESIGN_FROZEN"),
        ("4.1","M3 factorial diagnostics","design.csv;configs/protocol.json","A/G","reuse endpoints only after identity/event check","DESIGN_FROZEN"),
        ("4.2","selected production map nodes","map_nodes.csv;design.csv","A/G","node selection frozen before new RF","DESIGN_FROZEN"),
        ("4.3","raw-event survival curves","existing_series.json","G","five horizons; late-loss denominators","PLANNED_REUSE"),
        ("5","statistics, reuse and restart policy","configs/reuse_policy.json;configs/protocol.json","A/C-H","replica inference; unknown separate","DESIGN_FROZEN"),
        ("6","targeted literature novelty check","NOVELTY_MATRIX.md","B","verified primary formulas and sections","PLANNED"),
        ("7-9","figures, manuscript and portable delivery","article/pra_counterrotating_multipoles/","H","number traceability; PDF visual QC; clean build","PLANNED"),
    ]
    return [dict(v5_section=s,requirement=r,artifact=a,stage=t,acceptance=c,status=z) for s,r,a,t,c,z in data]


def legacy_file_catalog():
    entries=[]
    def add(relative,backend,event,representation,field_reference,starts,role="raw_V3"):
        rows=read_csv(f"{GEO}/geometry_v3/{relative}")
        entries.append(dict(path=f"{GEO}/geometry_v3/{relative}",backend=backend,event_method=event,
            field_representation=representation,field_reference=field_reference,
            starts_reference=starts,case_count=len({r["case"] for r in rows}),outcome_rows=len(rows),
            horizon_RF=1000,status_mapping="0 retained;1 first exit;2 numerical_error",
            aggregation_role=role))
    for lo,hi in ((0,80),(80,160),(160,240),(240,303)):
        add(f"rf_64_{lo}_{hi}.csv","Yoshida64","full_step_endpoint",
            "symmetry_projected_h50_RSD",f"{GEO}/geometry_v3/design.csv + coeff.npy row case",
            f"{GEO}/geometry_v3/starts.bin; velocity scale per case")
    for step in (64,128):
        add(f"controls/rf_{step}_0_24.csv",f"Yoshida{step}","full_step_endpoint",
            "projected_h50_h35_or_MFS_per_control_case",f"{GEO}/geometry_v3/control_design.csv + control_coeff.npy",
            f"{GEO}/geometry_v3/controls/starts.bin")
    for relative in ("dop_16_0_10.csv","dop_16_1_9.csv","dop_64_0_10.csv","dop_64_1_11.csv"):
        add(relative,"Numba_DOP853_cap"+relative.split("_")[1],"dense_Bernstein_first_exit_floating_point",
            "projected_h50_h35_or_MFS_per_control_case",f"{GEO}/geometry_v3/control_design.csv + control_coeff.npy",
            f"{GEO}/geometry_v3/starts.csv first 1024")
    add("dop_ablation.csv","Numba_DOP853_cap16","dense_Bernstein_first_exit_floating_point",
        "symmetry_projected_h50",f"{GEO}/geometry_mechanism_v2/cases.csv + coeff.npy rows 28,29,30,31,34,35",
        f"{GEO}/geometry_v3/starts.csv first 1024")
    add("cutoff/rf_128_0_16.csv","Yoshida128","full_step_endpoint",
        "MFS_N48_N96",f"{GEO}/geometry_v3/cutoff/design.csv + cases.bin",
        f"{GEO}/geometry_v3/cutoff/starts.bin")
    add("holdout/rf_128_0_6.csv","Yoshida128","full_step_endpoint",
        "symmetry_projected_h50_RSD",f"{GEO}/geometry_v3/holdout/design.csv + cases.bin",
        f"{GEO}/geometry_v3/holdout/starts.csv independent k8..11")
    if sum(r["outcome_rows"] for r in entries)!=406528:
        raise ValueError("Raw V3 catalog double-counts or omits outcomes")
    return entries


def inventory():
    expected, roles = {}, {}
    for rel,h in read_json(f"{LONG}/MANIFEST_SHA256.json").items():
        expected[rel]=h
        roles[rel]="legacy_long_manifest"
    for rel,entry in read_json(f"{GEO}/IMPORT_MANIFEST.json")["files"].items():
        path=f"{GEO}/{rel}"
        expected[path]=entry["sha256"]
        roles[path]="imported_V2_V3"
    extra = [f"{LONG}/MANIFEST_SHA256.json",f"{GEO}/IMPORT_MANIFEST.json",
             "docs/PRA_COUNTERROTATING_MULTIPOLES_V5_PLAN_RU.md","pyproject.toml",
             "src/three_phase_trap/compiled_acceptance.py","src/three_phase_trap/native/dop853_n48.cpp",
             "src/three_phase_trap/dimensionless_dynamics_v12.py","src/three_phase_trap/direct_fem.py",
             "src/three_phase_trap/direct_fem_dynamics.py","src/three_phase_trap/rf_reconstruction.py",
             "scripts/run_acceptance_v12.py","scripts/run_long_time_confinement.py",
             "scripts/build_direct_fem.py","scripts/build_compiled_acceptance.py",
             "scripts/verify_geometry_mechanism_data.py",
             "scripts/pra_counterrotating_multipoles/prepare_design.py",
             "scripts/pra_counterrotating_multipoles/RUN_REPRODUCE.md",
             "tests/test_pra_v5_design.py",
             "outputs/article_control_study/v6/build/build.json",
             "outputs/article_control_study/v6/build/dop853_n48.dll"]
    for mesh in (50,35):
        extra.append(f"outputs/octupole_comparison_home/confinement_maps_v11/fields/h{mesh}_P4_C/reconstruction_N48_C.json")
        for name in ("diagnostic_N48.json","sector_solution.npz","complete.json"):
            extra.append(f"outputs/abc_validation/direct_fem_validation/v2/h{mesh}_P4/{name}")
        for name in ("trap.msh","sector.msh"):
            extra.append(f"outputs/meshes/gmsh_{mesh}um/{name}")
    rows=[]
    for relative in sorted(set(expected)|set(extra)):
        path=safe_relative(ROOT,relative)
        if not path.is_file():
            if relative.endswith("complete.json"):
                continue  # Some versioned FEM exports use diagnostic files instead.
            raise ValueError(f"Missing baseline input: {relative}")
        data=path.read_bytes()
        actual=sha(data)
        if relative in expected and actual!=expected[relative]:
            raise ValueError(f"Baseline checksum mismatch: {relative}")
        rows.append(dict(path=relative,bytes=len(data),sha256=actual,
                         role=roles.get(relative,"production_code_field_or_build"),
                         original_manifest_sha256=expected.get(relative,"")))
    build=read_json("outputs/article_control_study/v6/build/build.json")
    for path,key in (("src/three_phase_trap/native/dop853_n48.cpp","source_sha256"),
                     ("outputs/article_control_study/v6/build/dop853_table.h","header_sha256"),
                     ("outputs/article_control_study/v6/build/dop853_n48.dll","dll_sha256")):
        if sha((ROOT/path).read_bytes())!=build[key]:
            raise ValueError(f"Frozen compiled build mismatch: {path}")
    return rows


def bundle(source_tz: Path):
    source=source_tz.read_bytes()
    if sha(source)!=TZ_SHA:
        raise ValueError("V5 input document differs from the reviewed version")
    if git("rev-parse","HEAD") != BASELINE or git("branch","--show-current") != BRANCH:
        raise ValueError("Freeze must start at the reviewed baseline on the dedicated V5 branch")
    if git("diff","--name-only",BASELINE):
        raise ValueError("Tracked baseline files changed; review before freezing")
    remote=dict(line.split()[::-1] for line in git("ls-remote","origin",
                "refs/heads/codex/long-time-confinement-manuscript","refs/heads/master").splitlines())
    if remote.get("refs/heads/codex/long-time-confinement-manuscript")!=BASELINE:
        raise ValueError("Remote baseline advanced; review before freezing")
    if remote.get("refs/heads/master")!=MASTER:
        raise ValueError("Remote master changed; review before freezing")
    inputs=inventory()
    sys.path.insert(0,str(ROOT/"scripts"))
    from verify_geometry_mechanism_data import verify as verify_geometry
    geometry_audit=verify_geometry()
    seeds=seed_registry()
    syn,abl,error=make_starts(seeds)
    templates={}
    for name,rows in (("synthetic",syn),("ablation_lab",abl)):
        for rep in sorted({r["replicate"] for r in rows}):
            templates[name,rep]=sha(csv_bytes([r for r in rows if r["replicate"]==rep]))
    fields,series,c4=fields_and_series()
    config=read_json(f"{LONG}/ablation_h50_cap16_N1000/config.json")
    g_ref=4*c4*config["models"]["R"]["coupling"]
    requests,runs,pilot,nodes=make_design(seeds,fields,g_ref,templates)
    native_ids=native_diagnostic_ids()
    reuse_rows=reuse_decisions(requests,runs,fields)
    catalog=legacy_file_catalog()
    counts={family:dict(requests=sum(r["series"]==family for r in requests),
                        unique_case_replicates=len({r["case_id"] for r in requests if r["series"]==family}),
                        RF_or_averaged_outcomes=256*len({r["case_id"] for r in requests if r["series"]==family}))
            for family in sorted({r["series"] for r in requests})}
    if counts["synthetic_main"]["RF_or_averaged_outcomes"]!=90112:
        raise ValueError("Synthetic design budget changed")
    protocol=dict(schema_version=1,stage="A",status="FROZEN_DESIGN_NOT_EXECUTED",
                  mass_kg=MASS,charge_C=CHARGE,frequency_Hz=100000,R_ap_m=RADIUS,
                  injection_radius_m=.0075,rod_centres_m=.010,outer_ground_radius_m=.025,
                  kappa_R0=config["models"]["R"]["coupling"],c4_h50_abs=c4,g_ref=g_ref,
                  g_ref_definition="4*abs(P4_h50_n4)*kappa_R0",rho_i=RHO_I,
                  synthetic=dict(pairs=PAIRS,beta=BETAS,g_scales=[.5,1.],eta=[.25,1.],
                                 horizon_RF=1000,phase_rad=0.,
                                 centre_velocity_rule="d(X/R)/d(tau) = g*sqrt(eta)*(vx_unit,vy_unit)",
                                 lab_velocity_rule="same units; micromotion transform required only for fixed_centre",
                                 E_star_eV_rule="mass*Omega^2*R^2*g^2/(2*elementary_charge)",
                                 Emax_eV_rule="eta*E_star_eV",time_tau="Omega*t",time_RF="tau/(2*pi)",
                                 phase_convention="phi_p=pi/2;phi_n=-pi/2;matches baseline positive c4,c8",
                                 common_centre_IDs_across_beta=True),
                  ablation=dict(replicates=16,points_per_replicate=256,
                                total_points_per_field=4096,existing_replicates=[0,1,2,3],
                                new_replicates=list(range(4,16)),fields="R,S x n4,n4n8,full,no8",
                                stopping_rule="fixed_4096_per_field_no_stopping_on_CI_sign"),
                  gates=["B:theory_and_normalization_verified","C:force_launch_dense_event_restart_verified"],
                  numerical_targets=dict(margin_boundary_band_Estar=1e-10,identity_absolute_relative=1e-10,
                                         acceptance_quadrature_absolute_relative=1e-5,
                                         net_cap_mesh_retention_pp=1.,leading_coefficient_relative=.01,
                                         minimax_barrier_relative=.03,
                                         unresolved="report [retained/M,(retained+unknown)/M]; never impute fates"),
                  statistics=dict(independent_unit="scramble",paired_CI="Student-t over scramble differences, 95% pointwise",
                                  late_loss_CI="delete-one-scramble jackknife over eight historical replicas",
                                  numerical_sensitivity="reported separately from sampling CI"),
                  conditional_rules=dict(phase_extension="extend all remaining fixed replicas for the selected pair if any phase-vs-zero pilot difference >=1pp or any unresolved outcome; baseline replica aliases main",
                                         g4="optional only if no selected pair has >1pp increase from g1 to g2 in RF exits among blocked IDs at beta=.65892 beyond cap sensitivity; record decision before g4 runs",
                                         extra_cap64="all unexpected-effect cases and strongest retained claim cases",
                                         FEM_expansion="adjacent radii if field/barrier/retention disagreement",
                                         map_expansion="neighbouring nodes if >1pp net or sign not numerically resolved"),
                  deferred_selections=dict(native_P4="IDs and geometry assignments frozen in native_diagnostic_ids.csv; verify extraction and native event implementation before running",
                                           FEM_N96="selected field-cutoff sensitivity only",
                                           M3_extra_phase_lambda="only absent cases after archive matching; phase pi/2,lambda .5,2",
                                           native_scope="16-32 diagnostic IDs plus disputed IDs; not a population estimate"))
    reuse=dict(schema_version=1,rule="all_conditions_required",conditions=[
        "actual full field coefficients, reference radius, representation and voltage agree",
        "launch protocol, actual states, ID, seed and replicate agree",
        "phase sign, absolute start RF time, units and aperture agree",
        "backend binary/source, tolerances, step cap and event definition agree",
        "horizon is sufficient; earlier exits are absorbing; no reinjection",
        "status and censoring are resolved; unknown never relabelled retained/escaped"],
        non_equivalences=["symmetry_projected != full_complex", "MFS != FEM", "Yoshida_endpoint != DOP853_dense",
                          "fixed_lab != fixed_centre", "N48 != native_P4", "same_counts != same_cases"],
        beta_zero="n and phi_n absent from physical identity; requested rows alias the same canonical case",
        status="candidate_reuse_requires_identity_check; no new run is marked completed by this design",
        old_starts="actual archived numbers preserved; regenerated mapping checked only as diagnostic",
        historical_2048="first 1024 (replicas 0-3) are ablation inputs; other original replicas reserved and distinct from new replication")
    provenance=dict(schema_version=1,baseline_commit=BASELINE,baseline_branch="codex/long-time-confinement-manuscript",
                    working_branch=BRANCH,remote_heads=remote,source_document_sha256=TZ_SHA,
                    frozen_at_UTC=datetime.now(timezone.utc).isoformat(),
                    client_date_Moscow="2026-12-05",python=platform.python_version(),
                    packages={n:importlib.metadata.version(n) for n in ("numpy","scipy","matplotlib","scikit-fem","pytest")},
                    platform=platform.platform(),generator_sha256=sha(Path(__file__).read_bytes()),
                    source_state="baseline tracked files plus pre-existing untracked implementation plan",
                    input_files=len(inputs),long_manifest_verified=101,geometry_audit=geometry_audit,
                    historical_start_max_abs_error=error,counts=counts,
                    limitations=["Theory and RF/FEM adapter not executed in stage A",
                                 "new FEM coefficients and matched voltages require stage E",
                                 "conditional selection rules are frozen; outcome-dependent extensions require logged amendment",
                                 "supplementary missing-case selection uses frozen rules; actual reuse requires later identity check"],
                    work_performed="hash/completeness checks; design and starts only; zero new RF/FEM integrations")
    result={"configs/TZ_PRA_counterrotating_multipoles_V5.md":source,
            "configs/protocol.json":json_bytes(protocol),"configs/reuse_policy.json":json_bytes(reuse),
            "provenance.json":json_bytes(provenance),"design.csv":csv_bytes(requests),
            "canonical_cases.json":json_bytes(runs),"pilot.csv":csv_bytes(pilot),
            "map_nodes.csv":csv_bytes(nodes),"seeds.csv":csv_bytes(seeds),
            "native_diagnostic_ids.csv":csv_bytes(native_ids),"requirements_matrix.csv":csv_bytes(requirements_matrix()),
            "legacy_file_catalog.csv":csv_bytes(catalog),
            "reuse_decisions.csv":csv_bytes(reuse_rows),
            "starts/synthetic_unit_disk.csv":csv_bytes(syn),"starts/ablation_lab.csv":csv_bytes(abl),
            "fields/legacy_fields.json":json_bytes(fields),"existing_series.json":json_bytes(series),
            "input_inventory.csv":csv_bytes(inputs)}
    return result


def write_bundle(output, files):
    # Preflight the entire destination before changing anything.
    for relative,data in files.items():
        path=safe_relative(output,relative)
        if path.exists() and path.read_bytes()!=data:
            raise ValueError(f"Refusing to overwrite frozen artifact: {relative}; use a new version")
    manifest=json_bytes({p:dict(sha256=sha(data),bytes=len(data)) for p,data in sorted(files.items())})
    target=output/"MANIFEST_SHA256.json"
    if target.exists() and target.read_bytes()!=manifest:
        raise ValueError("Existing freeze manifest differs; use a new version")
    for relative,data in [*files.items(),("MANIFEST_SHA256.json",manifest)]:
        path=safe_relative(output,relative)
        if path.exists():
            continue
        path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_name(path.name+".tmp")
        temp.write_bytes(data)
        os.replace(temp,path)


def check(output):
    manifest=json.loads((output/"MANIFEST_SHA256.json").read_text(encoding="utf-8"))
    for relative,expected in manifest.items():
        data=safe_relative(output,relative).read_bytes()
        if len(data)!=expected["bytes"] or sha(data)!=expected["sha256"]:
            raise ValueError(f"Frozen artifact changed: {relative}")
    provenance=json.loads((output/"provenance.json").read_text(encoding="utf-8"))
    if provenance["generator_sha256"]!=sha(Path(__file__).read_bytes()):
        raise ValueError("Generator differs from the frozen source")
    for row in csv.DictReader(io.StringIO((output/"input_inventory.csv").read_text(encoding="utf-8"))):
        data=safe_relative(ROOT,row["path"]).read_bytes()
        if sha(data)!=row["sha256"] or len(data)!=int(row["bytes"]):
            raise ValueError(f"Baseline input changed: {row['path']}")
    requests=list(csv.DictReader(io.StringIO((output/"design.csv").read_text(encoding="utf-8"))))
    runs=json.loads((output/"canonical_cases.json").read_text(encoding="utf-8"))
    ids={r["case_id"] for r in runs}
    if len(ids)!=len(runs) or {r["case_id"] for r in requests}!=ids:
        raise ValueError("Design/canonical case mismatch")
    for run in runs:
        if run["case_id"]!=digest(run["identity"]):
            raise ValueError("Canonical physical identity changed")
    main={r["case_id"] for r in requests if r["series"]=="synthetic_main"}
    if len(main)*256!=90112:
        raise ValueError("Incorrect main budget")
    if sha((output/"configs/TZ_PRA_counterrotating_multipoles_V5.md").read_bytes())!=TZ_SHA:
        raise ValueError("Source document mismatch")
    return dict(status="PASS",stage="A",frozen_files=len(manifest),
                input_files=provenance["input_files"],design_rows=len(requests),
                canonical_case_replicates=len(runs),synthetic_main_outcomes=len(main)*256,
                RF_FEM_integrations_started=0,
                deferred=provenance["limitations"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze",action="store_true")
    mode.add_argument("--check",action="store_true")
    parser.add_argument("--source-tz",type=Path)
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    if args.freeze:
        if args.source_tz is None:
            parser.error("--freeze requires --source-tz")
        if (args.output/"MANIFEST_SHA256.json").exists():
            raise ValueError("Already frozen: use --check; never regenerate over a frozen dataset")
        write_bundle(args.output,bundle(args.source_tz))
    print(json.dumps(check(args.output),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
