"""Read-only consistency checks for the unified audit (no integration or fetch)."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import pandas as pd
from three_phase_trap import retention_v21 as v
from theory_sources import base

d = base / "outputs/unified_retention_theory_audit"


def verify():
    v.verify_old()
    for manifest in (v.D / "SHA256.json", d / "SHA256.json"):
        for path, expected in json.loads(manifest.read_text()).items():
            with (base / path).open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, path
    for path in d.glob("*.md"):
        for url in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8-sig")):
            assert url.startswith("https://") or (d / url).is_file(), (path, url)
    evidence = pd.read_csv(d / "EVIDENCE_MATRIX.csv")
    for commit, data in evidence.groupby("commit"):
        paths = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", commit],
                                        cwd=base).decode().splitlines()
        assert set(data.source) <= set(paths), commit
    edge = pd.read_csv(d / "edge.csv").set_index("field")
    assert edge.at["R48","D"] < 1e-10
    assert abs(edge.at["R48","mean"] - edge.at["S48","mean"]) < 1e-9
    assert edge.at["S48","Bmin"] < edge.at["S48","path_lower_grid"] < 1
    assert pd.read_csv(d / "quadrature_check.csv").max_abs_eV.max() < 1e-12
    assert pd.read_csv(d / "grid_check.csv").iloc[:,1:].abs().max().max() < 2e-6
    pairs = pd.read_csv(d / "paired.csv")
    assert (pairs.gained - pairs.lost == pairs.n_new - pairs.n_ref).all()
    assert list(pairs[pairs.new == "n4n8"].gained) == [85, 10]
    replay = pd.read_csv(d / "replay.csv")
    assert replay.n.sum() == 41984 and not replay[["different","alternative_diff"]].any().any()
    tr = pd.read_csv(d / "transfer.csv").query('case=="base"')
    assert len(tr) == 80 and tr.valid.sum() == 40901
    assert abs(tr.bias_pp.abs().mean() - 1.368892) < 1e-5
    print("Verified V20, V21, audit hashes, links, evidence and numerical checks.")


if __name__ == "__main__":
    verify()
