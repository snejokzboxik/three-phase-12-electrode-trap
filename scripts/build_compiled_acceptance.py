"""Build the separate full-N48 DOP853 backend; historical kernels unchanged."""
from pathlib import Path
import hashlib,json,subprocess,platform,sys
import numpy as np
import scipy
from scipy.integrate._ivp import dop853_coefficients as c
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"outputs/article_control_study/v6/build"


def main():
    if (OUT.parent/'protocol.json').exists():
        info=json.loads((OUT/'build.json').read_text())
        for path,key in [(ROOT/'src/three_phase_trap/native/dop853_n48.cpp','source_sha256'),
                         (OUT/'dop853_table.h','header_sha256'),(OUT/'dop853_n48.dll','dll_sha256')]:
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=info[key]:
                raise RuntimeError(f'Frozen build missing or changed: {path}. Use a separate study directory for a new build.')
        print('Frozen cohort build verified and preserved; no files overwritten.',flush=True)
        return
    OUT.mkdir(parents=True,exist_ok=True)
    values={"AA":c.A,"BB":c.B,"CC":c.C,"EE3":c.E3,"EE5":c.E5,"DD":c.D}
    lines=["// DOP853 numerical tableau exported from installed SciPy; BSD-3-Clause."]
    for name,a in values.items():
        dims="".join(f"[{n}]" for n in a.shape)
        def literal(x):
            return "{"+",".join(literal(v) for v in x)+"}" if np.ndim(x) else repr(float(x))
        lines.append(f"static const double {name}{dims}={literal(a)};")
    header=OUT/"dop853_table.h";header.write_text("\n".join(lines)+"\n")
    source=ROOT/"src/three_phase_trap/native/dop853_n48.cpp"
    dll=OUT/"dop853_n48.dll"
    compiler="C:/msys64/ucrt64/bin/g++.exe"
    command=[compiler,"-std=c++17","-O3","-ffp-contract=off","-shared","-static","-static-libgcc","-static-libstdc++",
             "-I",str(OUT.relative_to(ROOT)),str(source.relative_to(ROOT)),"-o",str(dll.relative_to(ROOT))]
    subprocess.run(command,check=True,cwd=ROOT)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    info={"compiler":subprocess.check_output([compiler,"--version"],text=True).splitlines()[0],"command":command,
        "python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,
        "source_sha256":sha(source),"header_sha256":sha(header),"dll_sha256":sha(dll),
        "tableau_origin":"installed scipy.integrate._ivp.dop853_coefficients; numerical coefficients, SciPy BSD-3-Clause",
        "fast_math":False,"fp_contraction":False}
    (OUT/"build.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info,indent=2),flush=True)


if __name__=="__main__":
    main()
