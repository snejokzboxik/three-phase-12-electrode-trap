"""Build V5 stage B analytic tables from the frozen stage A launch design; no RF/FEM runs."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

from acceptance_integral import (acceptance_probability,acceptance_reference,energy_margin,
                                 classify_margin,standing_barrier,barrier_switch_beta,saturation_beta)
from verify_identities import run_verification,PAIRS

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/"outputs/pra_counterrotating_multipoles/v5"
OUT=BASE/"analysis/theory"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def write_csv(name,rows):
    with (OUT/name).open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def plot_preview():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"svg.fonttype":"none","mathtext.fontset":"stix"})
    fig,axes=plt.subplots(2,2,figsize=(7.1,5.6),layout="constrained")
    betas=np.linspace(0,3,601)
    for ax,(p,n) in zip(axes[0],((4,8),(2,4))):
        values=[standing_barrier(p,n,float(b))["global_barrier"] for b in betas]
        ax.plot(betas,1+betas**2,color="#0072B2",label="Counter-rotating")
        ax.plot(betas,values,color="#D55E00",ls="--",label="Standing, global")
        ax.axhline(1,color="#666666",ls=":",label="Leading mode")
        ax.axvline((p-1)/(n-1),color=".6",ls=":",lw=.8)
        ax.axvline(2,color=".6",ls="--",lw=.8)
        ax.set(xlabel=r"$\beta$",ylabel=r"$B/E_*$",title=f"p={p}, n={n}",xlim=(0,3))
    axes[0,0].legend(fontsize=7)
    for ax,eta in zip(axes[1],(.25,1.)):
        for p,n,style in ((2,4,"-"),(4,8,"--"),(4,12,":")):
            bs=np.linspace(0,1.5,121)
            values=[acceptance_probability(p,n,float(b),eta) for b in bs]
            ax.plot(bs,values,ls=style,label=f"({p},{n})")
        ax.set(xlabel=r"$\beta$",ylabel=r"$P_{\rm av}$",title=rf"Centre measure, $\eta={eta:g}$",
               xlim=(0,1.5),ylim=(.7,1.01))
        ax.legend(fontsize=7)
    for ax,label in zip(axes.flat,"abcd"):
        ax.text(.02,.89 if label in "cd" else .97,f"({label})",transform=ax.transAxes,va="top",fontweight="bold")
        ax.tick_params(direction="in")
    fig.savefig(OUT/"theory_preview.pdf")
    fig.savefig(OUT/"theory_preview.svg")
    fig.savefig(OUT/"theory_preview.png",dpi=300)
    plt.close(fig)


def main():
    spec=importlib.util.spec_from_file_location("stage_a",ROOT/"scripts/pra_counterrotating_multipoles/prepare_design.py")
    stage_a=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage_a)
    freeze=stage_a.check(BASE)
    OUT.mkdir(parents=True,exist_ok=True)
    identities=run_verification()
    write_json("identity_audit.json",identities)
    protocol=json.loads((BASE/"configs/protocol.json").read_text())
    starts=read_csv(BASE/"starts/synthetic_unit_disk.csv")
    xy=np.array([[float(r["x_R"]),float(r["y_R"])] for r in starts])
    vunit=np.array([[float(r["vx_unit"]),float(r["vy_unit"])] for r in starts])
    reps=np.array([int(r["replicate"]) for r in starts])
    cache={}
    discrete=[]
    def evaluate(p,n,beta,eta):
        key=(p,n if beta else None,beta,eta)
        if key in cache:
            return cache[key]
        neval=n if beta else p+1
        p64=acceptance_probability(p,neval,beta,eta,order=64)
        p128=acceptance_probability(p,neval,beta,eta,order=128)
        reference=acceptance_reference(p,neval,beta,eta)
        margin=energy_margin(p,neval,beta,xy,math.sqrt(eta)*vunit)
        classes=classify_margin(margin,tolerance=1e-10)
        blocked=np.array([int(np.count_nonzero(classes[reps==rep]==1)) for rep in range(4)])
        hw=float(t.ppf(.975,3)*np.std(blocked/256,ddof=1)/2)
        result=dict(analytic_case_key=hashlib.sha256(json.dumps(key).encode()).hexdigest(),
                    P_av=p128,P_order64=p64,P_reference_double=reference,
                    quadrature_doubling_abs_error=abs(p128-p64),
                    independent_double_abs_error=abs(p128-reference),
                    P_discrete=float(np.count_nonzero(classes==1)/1024),
                    discrete_95_pointwise_halfwidth=hw,blocked_count=int(np.count_nonzero(classes==1)),
                    boundary_count=int(np.count_nonzero(classes==0)),
                    accessible_count=int(np.count_nonzero(classes==-1)),
                    blocked_by_replicate=json.dumps(blocked.tolist()),
                    beta_saturation=saturation_beta(p,neval,eta))
        for r,mu,status in zip(starts,margin,classes):
            discrete.append(dict(analytic_case_key=result["analytic_case_key"],p=p,n=n if beta else "",
                                 beta=beta,eta=eta,id=r["id"],replicate=r["replicate"],seed=r["seed"],
                                 margin_Estar=float(mu),energetic_class={1:"strict_blocked",0:"boundary_band",-1:"accessible"}[int(status)]))
        cache[key]=result
        return result
    rows=[]
    max_lost=0
    for p,n in PAIRS:
        for beta in (0.,.25,.65892,1.):
            for eta in (.25,1.):
                result=evaluate(p,n,beta,eta)
                m0=energy_margin(p,n,0.,xy,math.sqrt(eta)*vunit)
                m1=energy_margin(p,n,beta,xy,math.sqrt(eta)*vunit)
                lost=int(np.count_nonzero((m0>1e-10)&(m1<=1e-10)))
                rescued=int(np.count_nonzero((m0 < -1e-10)&(m1>1e-10)))
                max_lost=max(max_lost,lost)
                for scale in (.5,1.):
                    g=protocol["g_ref"]*scale
                    energy=protocol["mass_kg"]*(2*math.pi*protocol["frequency_Hz"])**2*protocol["R_ap_m"]**2*g*g/(2*protocol["charge_C"])
                    rows.append(dict(p=p,n=n,beta=beta,g_scale=scale,g=g,eta=eta,rho_i=.9375,
                                     E_star_eV=energy,Emax_eV=eta*energy,measure="fixed_centre_uniform_area",
                                     **result,rescued_averaged_IDs=rescued,lost_averaged_IDs=lost))
    if max_lost or len(rows)!=96:
        raise AssertionError("Frozen analytic design or centre set inclusion failed")
    write_csv("acceptance_grid.csv",rows)
    write_csv("discrete_margins.csv",discrete)
    case_rows=[]
    for r in json.loads((BASE/"canonical_cases.json").read_text()):
        identity=r["identity"]
        field=identity["field"]
        if field.get("kind")!="ideal_prescribed_two_helicities":
            continue
        eligible=identity["launch_protocol"]=="fixed_centre"
        params=identity["params"]
        result=evaluate(field["p"],field["n"] or field["p"]+1,field["beta"],params["eta"]) if eligible else None
        case_rows.append(dict(case_id=r["case_id"],launch_protocol=identity["launch_protocol"],
                              eligible=eligible,analytic_case_key=result["analytic_case_key"] if eligible else "",
                              P_av=result["P_av"] if eligible else "",
                              reason="leading_averaged_centre_measure_only" if eligible else "fixed_lab_measure_requires_field_dependent_inverse_at_stage_C"))
    write_csv("case_predictions.csv",case_rows)
    barrier_rows=[]
    for p,n in PAIRS:
        switch=barrier_switch_beta(p,n)
        for beta in np.linspace(0,3,601):
            values=standing_barrier(p,n,float(beta))
            barrier_rows.append(dict(p=p,n=n,beta=float(beta),B_counterrotating=1+beta*beta,
                                     B_leading=1.,beta_inner_onset=(p-1)/(n-1),beta_global_switch=switch,**values))
    write_csv("barriers_beta_0_3.csv",barrier_rows)
    fields=json.loads((BASE/"fields/legacy_fields.json").read_text())
    f=fields["P4_h50_R_full"]
    c4=abs(complex(f["sine_real"][4],f["sine_imag"][4]))
    c8=abs(complex(f["sine_real"][8],f["sine_imag"][8]))
    beta_actual=2*c8/c4
    bar=standing_barrier(4,8,beta_actual)
    Estar=protocol["mass_kg"]*(2*math.pi*protocol["frequency_Hz"])**2*protocol["R_ap_m"]**2*protocol["g_ref"]**2/(2*protocol["charge_C"])
    baseline=dict(model="two_mode_amplitude_proxy_not_full_N48",c4=c4,c8=c8,beta_from_FEM=beta_actual,
                  frozen_synthetic_beta=.65892,inner_radius_mm=8*bar["interior_radius"],
                  E_star_eV=Estar,standing_global_barrier_eV=Estar*bar["global_barrier"],**bar)
    write_json("baseline_two_mode.json",baseline)
    plot_preview()
    qerr=max(r["quadrature_doubling_abs_error"] for r in rows)
    referr=max(r["independent_double_abs_error"] for r in rows)
    if qerr>1e-5 or referr>1e-8:
        raise AssertionError("Acceptance quadrature target not met")
    audit=dict(status="PASS",stage="B_numerical_theory",stage_A_check=freeze["status"],
               input_stage_A_manifest_sha256=sha(BASE/"MANIFEST_SHA256.json"),
               analytic_grid_rows=len(rows),unique_analytic_measures=len(cache),
               discrete_margin_rows=len(discrete),boundary_band_rows=sum(r["energetic_class"]=="boundary_band" for r in discrete),
               predictions_for_frozen_synthetic_cases=len(case_rows),
               fixed_lab_predictions_excluded=sum(not r["eligible"] for r in case_rows),
               quadrature_order_doubling_max_absolute=qerr,independent_double_integral_max_absolute=referr,
               pointwise_inclusion_lost_IDs=max_lost,barrier_table_rows=len(barrier_rows),
               max_identity_relative_error=max(identities["pure_pair_phase_max_error"],
                   max(max(x.values()) for x in identities["polynomial_RF_average_checks"].values())),
               baseline_two_mode=baseline,RF_FEM_trajectory_integrations=0,
               caveat="PASS for derivation/numerical theory only; literature scope and PDF QC reported separately")
    write_json("theory_audit.json",audit)
    claims=[
        ("B01","FG decomposition and energy normalization","general_derivation.tex Eqs.1-7","identity_audit.json","PASS","standard leading high-frequency approximation"),
        ("B02","Pointwise addition to EMPTY opposite family and minimax monotonicity","general_derivation.tex section1","identity_audit.json","PASS","same Psi(0), fixed F; not occupied-family monotonicity"),
        ("B03","Adding a higher mode to an occupied family need not improve Psi","general_derivation.tex section1","identity_audit.json occupied_family_counterexample","PASS_NEGATIVE_EXAMPLE","local pointwise statement; no universal improvement"),
        ("B04","Standing GLOBAL two-mode minimax","general_derivation.tex Eqs.13-14","barriers_beta_0_3.csv;identity_audit.json","PASS","not a full-spectrum/native-FEM criterion"),
        ("B05","Strict aperture criterion, equality touch, finite accessible exit","general_derivation.tex Theorem1 and Eqs.15-19","identity_audit.json exact_harmonic_orbit_checks","PASS","averaged central dynamics; equality separately classified"),
        ("B06","Nested strict blocked sets at fixed centre state","general_derivation.tex Eq.20","acceptance_grid.csv;discrete_margins.csv","PASS","fixed leading amplitude; no assertion for fixed lab starts"),
        ("B07","Uniform-disk centre measure and angular primitive","general_derivation.tex Eqs.21-26","acceptance_grid.csv;theory_audit.json","PASS","continuous probability differs from discrete 1024-ID estimate"),
        ("B08","Baseline two-mode standing barrier 0.95839 eV","general_derivation.tex section2","baseline_two_mode.json","PASS_MODEL_PROXY","actual h50 amplitude proxy; not exact full-N48 barrier"),
        ("B09","Universal monotonic full RF survival","not derived","no new RF simulations","NOT_ESTABLISHED","must be tested in C/D; not licensed by B05-B07"),
        ("B10","Publication priority of specialized theorem/integral","NOVELTY_MATRIX.md","literature_sources.json","UNESTABLISHED","bounded review; three required full texts unavailable"),
    ]
    write_csv("claims_audit.csv",[dict(claim_id=i,claim=c,derivation=d,evidence=e,status=s,scope=l)
                                  for i,c,d,e,s,l in claims])
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
