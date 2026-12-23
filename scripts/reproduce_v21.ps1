$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $env:PYTHONPATH="src;scripts;$env:PYTHONPATH"
    $env:NUMBA_NUM_THREADS='4'
    $env:OPENBLAS_NUM_THREADS='1'
    foreach ($stage in 'run','normalization','tables','mechanism','spatial','check','plot','verify') {
        python "scripts/${stage}_v21.py"
        if ($LASTEXITCODE -ne 0) { throw "V21 failed at $stage" }
    }
} finally { Pop-Location }
