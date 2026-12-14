"""Protect experiment identity, paired starts and immutable V5 input freezes."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

PATH=Path(__file__).resolve().parents[1]/"scripts/pra_counterrotating_multipoles/prepare_design.py"
SPEC=importlib.util.spec_from_file_location("pra_v5_design",PATH)
design=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(design)


@pytest.fixture(scope="module")
def experiment():
    fields,_,c4=design.fields_and_series()
    config=design.read_json(f"{design.LONG}/ablation_h50_cap16_N1000/config.json")
    return design.make_design(design.seed_registry(),fields,4*c4*config["models"]["R"]["coupling"])


def test_core_budget_pilot_and_phase_reuse(experiment):
    rows,runs,pilot,_=experiment
    main={r["case_id"] for r in rows if r["series"]=="synthetic_main"}
    assert len(main)*256==90112
    assert len({r["case_id"] for r in pilot})*256==5632
    assert {r["case_id"] for r in pilot}<=main
    phase0={r["case_id"] for r in rows if r["series"]=="phase_pilot" and r["phase_rad"]==0}
    assert len(phase0)==2 and phase0<=main
    assert len({r["case_id"] for r in runs})==len(runs)


def test_only_absent_harmonic_aliases_across_requested_orders(experiment):
    rows,runs,_,_=experiment
    identities={r["case_id"]:r["identity"] for r in runs}
    pure=[r for r in rows if r["series"]=="synthetic_main" and
          r["requested_p"]==4 and identities[r["case_id"]]["field"]["beta"]==0]
    assert len(pure)==32
    assert len({r["case_id"] for r in pure})==16
    mixed=[r for r in rows if r["series"]=="synthetic_main" and
           r["requested_p"]==4 and identities[r["case_id"]]["field"]["beta"]==.65892]
    assert len({r["case_id"] for r in mixed})==32


def test_lab_centre_step_cap_and_replica_are_not_interchangeable(experiment):
    rows,_,_,_=experiment
    core={r["case_id"] for r in rows if r["series"]=="synthetic_main"}
    for family in ("fixed_lab_control","cap64_control"):
        control={r["case_id"] for r in rows if r["series"]==family}
        assert len(control)==20
        assert not control&core
    ids_by_rep=[{r["case_id"] for r in rows if r["series"]=="synthetic_main" and r["replicate"]==rep}
                for rep in range(4)]
    assert all(not a&b for i,a in enumerate(ids_by_rep) for b in ids_by_rep[i+1:])


def test_new_seeds_and_paired_start_measure():
    seeds=design.seed_registry()
    assert len(seeds)==len({r["seed"] for r in seeds})==28
    syn,abl,error=design.make_starts(seeds)
    assert len(syn)==1024 and len(abl)==4096 and error<2e-14
    assert sorted(r["id"] for r in syn)==list(range(1024))
    assert sorted(r["id"] for r in abl)==list(range(4096))
    for r in syn:
        assert r["x_R"]**2+r["y_R"]**2==pytest.approx(design.RHO_I**2*r["q1"],abs=1e-14)
        assert r["vx_unit"]**2+r["vy_unit"]**2==pytest.approx(r["q3"],abs=1e-14)
    old=np.loadtxt(design.ROOT/design.LONG/"source_archive/starts_p8.csv",delimiter=",",skiprows=1)
    actual=np.array([[r[k] for k in ("x_R","y_R","vx_Romega","vy_Romega")]
                     for r in abl if r["replicate"]<4])
    np.testing.assert_array_equal(actual,old[:1024])


def test_reuse_requires_verified_old_replica(experiment):
    rows,runs,_,_=experiment
    fields,_,_=design.fields_and_series()
    decisions=design.reuse_decisions(rows,runs,fields)
    approved=[r for r in decisions if r["decision"]=="reuse_verified_existing"]
    assert len(approved)==32 and sum(r["points"] for r in approved)==8192
    assert all(r["replicate"]<4 for r in approved)
    ablation=[r for r in rows if r["series"]=="ablation_16_replicates"]
    assert len(ablation)==128
    assert (len(ablation)-len(approved))*256==24576


def test_v3_catalog_keeps_backends_separate_without_double_counting():
    rows=design.legacy_file_catalog()
    assert len(rows)==len({r["path"] for r in rows})==13
    assert sum(r["outcome_rows"] for r in rows)==406528
    assert all(r["event_method"]=="full_step_endpoint" for r in rows if r["backend"].startswith("Yoshida"))
    assert all("dense" in r["event_method"] for r in rows if "DOP853" in r["backend"])


def test_freeze_preflight_prevents_partial_overwrite(tmp_path):
    design.write_bundle(tmp_path,{"a.json":b"old","nested/b.csv":b"old"})
    with pytest.raises(ValueError,match="overwrite"):
        design.write_bundle(tmp_path,{"new.json":b"new","a.json":b"changed"})
    assert (tmp_path/"a.json").read_bytes()==b"old"
    assert not (tmp_path/"new.json").exists()


@pytest.mark.parametrize("path",["../escape","/absolute","nested\\windows"])
def test_manifest_paths_cannot_escape_dataset(tmp_path,path):
    with pytest.raises(ValueError):
        design.safe_relative(tmp_path,path)
