"""Compare the control pilot's sampled paths across field meshes and time steps."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from run_article_control_pilot import sha, write_csv, write_json


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_paths(left_folder, left_case, right_folder, right_case, length_m):
    def load(folder, case):
        with (folder/"traces"/f"{case}.csv").open(encoding="utf-8",newline="") as stream:
            rows = list(csv.DictReader(stream))
        return rows, np.array([[float(r[k]) for k in ("reference_cycles","rho_x","rho_y")] for r in rows])
    left_rows,left = load(left_folder,left_case)
    right_rows,right = load(right_folder,right_case)
    if left.shape != right.shape or not np.allclose(left[:,0],right[:,0],rtol=0,atol=1e-10):
        raise ValueError("sample times differ; no positional comparison defined")
    if left_rows[-1]["status"] != "retained" or right_rows[-1]["status"] != "retained":
        raise ValueError("this pilot comparison requires full-horizon retained trajectories")
    delta = np.linalg.norm(left[:,1:]-right[:,1:],axis=1)*length_m*1e6
    return {"left":left_case,"right":right_case,"samples":len(delta),
            "position_vector_RMS_um":float(np.sqrt(np.mean(delta**2))),
            "position_max_sampled_difference_um":float(delta.max()),
            "final_position_difference_um":float(delta[-1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",required=True,type=Path)
    parser.add_argument("--controls",required=True,type=Path)
    args = parser.parse_args()
    left, right = args.pilot.resolve(), args.controls.resolve()
    configs = [read_json(folder/"config.json") for folder in (left,right)]
    for key in ("horizon_reference_cycles","reference_frequency_Hz","reference_voltage_V",
                "mass_kg","charge_C","length_m","initial_state_fixed_reference_units","initial_RF_phase_rad"):
        if configs[0][key] != configs[1][key]:
            raise ValueError(f"incompatible controls: {key}")
    if configs[0]["drives"]["compensated_down"] != configs[1]["drives"]["compensated_down"]:
        raise ValueError("compensated drives differ")
    if configs[0]["steps_per_fast_cycle"]*2 != configs[1]["steps_per_fast_cycle"]:
        raise ValueError("controls must halve the maximum time step")
    for scheme in ("R","D"):
        key = f"{scheme}_h50"
        if configs[0]["fields"][key] != configs[1]["fields"][key]:
            raise ValueError("time-step comparison uses different fields")
    for folder in (left,right):
        done = read_json(folder/"completion.json")
        if not done["all_cases_terminal"] or not done["legacy_constant_limit_passed"]:
            raise ValueError("pilot or constant-limit checks incomplete")
    rows = []
    for scheme in ("R","D"):
        case = f"{scheme}_h50_compensated_down"
        rows.append({"control":"time_step", "scheme":scheme,
                     **compare_paths(left,case,right,case,configs[0]["length_m"])})
        rows.append({"control":"field_mesh","scheme":scheme,
                     **compare_paths(right,f"{scheme}_h35_compensated_down",right,case,configs[0]["length_m"])})
    target = left/"numerical_controls.csv"
    write_csv(target,rows)
    write_json(left/"numerical_controls_sources.json",{
        "pilot":left.relative_to(ROOT).as_posix(),"controls":right.relative_to(ROOT).as_posix(),
        "source_sha256":{str((folder/file).relative_to(ROOT)):sha(folder/file)
                          for folder in (left,right) for file in ("config.json","summary.csv")},
        "metric":"raw position vector differences at shared 5-reference-cycle samples; not a continuum error bound",
        "comparisons":rows})
    for r in rows:
        print(f"{r['scheme']} {r['control']}: RMS={r['position_vector_RMS_um']:.9g} um; max={r['position_max_sampled_difference_um']:.9g} um")


if __name__ == "__main__":
    main()
