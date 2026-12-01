"""Verify imported V2/V3 hashes and completeness without rerunning calculations.

Uses only the Python standard library and does not modify any files.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/geometry_mechanism"


def checked_path(relative: str, parent: Path = BASE) -> Path:
    path = (parent / relative).resolve()
    if not path.is_relative_to(BASE.resolve()):
        raise ValueError(f"Path outside imported dataset: {relative}")
    return path


def check_series(paths: list[str], expected_cases: set[int]) -> dict:
    ids: dict[int, set[int]] = {}
    numerical_errors = 0
    rows = 0
    for relative in paths:
        with (BASE / "geometry_v3" / relative).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                case, identifier = int(row["case"]), int(row["id"])
                status_value = float(row["status"])
                if status_value not in (0, 1, 2):
                    raise ValueError(f"Invalid status in {relative}: {row}")
                status = int(status_value)
                exit_rf = float(row["exit_rf"])
                seen = ids.setdefault(case, set())
                if identifier in seen:
                    raise ValueError(f"Duplicate (case,id) in series: {(case, identifier)}")
                seen.add(identifier)
                if status == 0 and exit_rf != -1:
                    raise ValueError(f"Retained row has exit time: {relative}")
                if status == 1 and not (math.isfinite(exit_rf) and 0 <= exit_rf <= 1000):
                    raise ValueError(f"Exit outside 1000 RF horizon: {relative}")
                if status == 0 and "last_completed_RF" in row:
                    if not math.isclose(float(row["last_completed_RF"]), 1000, abs_tol=1e-8):
                        raise ValueError(f"Incomplete retained trajectory: {relative}")
                numerical_errors += status == 2
                rows += 1
    if set(ids) != expected_cases or any(v != set(range(1024)) for v in ids.values()):
        raise ValueError(f"Missing/unexpected cases or IDs in {paths}")
    if numerical_errors:
        raise ValueError(f"Numerical errors in {paths}: {numerical_errors}")
    return {"cases": len(ids), "outcomes": rows, "numerical_errors": numerical_errors}


def verify() -> dict:
    manifest = json.loads((BASE / "IMPORT_MANIFEST.json").read_text(encoding="utf-8"))
    total_bytes = 0
    for relative, expected in manifest["files"].items():
        data = checked_path(relative).read_bytes()
        if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
            raise ValueError(f"Imported bytes differ: {relative}")
        total_bytes += len(data)

    checksum_entries = 0
    for directory in ("geometry_mechanism_v2", "geometry_v3"):
        parent = BASE / directory
        for line in (parent / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            expected_hash, relative = line.split(maxsplit=1)
            data = checked_path(relative.lstrip("*"), parent).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected_hash:
                raise ValueError(f"Original SHA256SUMS mismatch: {directory}/{relative}")
            checksum_entries += 1

    series = {
        "scan": check_series([f"rf_64_{a}_{b}.csv" for a, b in
                              [(0, 80), (80, 160), (160, 240), (240, 303)]], set(range(303))),
        "fixed_step_64": check_series(["controls/rf_64_0_24.csv"], set(range(24))),
        "fixed_step_128": check_series(["controls/rf_128_0_24.csv"], set(range(24))),
        "dop_cap16": check_series(["dop_16_0_10.csv", "dop_16_1_9.csv"], set(range(12))),
        "dop_cap64": check_series(["dop_64_0_10.csv", "dop_64_1_11.csv"], {0, 1, 2, 3, 10, 11}),
        "dop_ablation_extra": check_series(["dop_ablation.csv"], {28, 29, 30, 31, 34, 35}),
        "cutoff": check_series(["cutoff/rf_128_0_16.csv"], set(range(16))),
        "new_scrambles": check_series(["holdout/rf_128_0_6.csv"], set(range(6))),
    }
    count = lambda key: series[key]["outcomes"]
    counts = {
        "scan": count("scan"),
        "fixed_step_controls": count("fixed_step_64") + count("fixed_step_128"),
        "dop_controls": count("dop_cap16") + count("dop_cap64"),
        "dop_ablation_extra": count("dop_ablation_extra"),
        "cutoff": count("cutoff"),
        "new_scrambles": count("new_scrambles"),
    }
    counts["total"] = sum(counts.values())
    summary = json.loads((BASE / "geometry_v3/summary.json").read_text(encoding="utf-8"))
    if counts != summary["counts"] or summary["all_numerical_errors"] != 0:
        raise ValueError("Raw outcome counts differ from the archived summary")
    return {"status": "passed", "scope": "geometry_mechanism_v2_v3_import",
            "imported_files": len(manifest["files"]), "imported_bytes": total_bytes,
            "original_checksum_entries": checksum_entries,
            "v3_outcomes": counts["total"], "series": series,
            "note": "Integrity and CSV completeness checks; no scientific recomputation."}


if __name__ == "__main__":
    try:
        print(json.dumps(verify(), indent=2))
    except (OSError, ValueError, KeyError) as error:
        print(json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=True))
        sys.exit(1)
