$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
try {
    $env:NUMBA_NUM_THREADS='4'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:PYTHONPATH="src;$env:PYTHONPATH"
    $jobs = @('run_retention_v20.py pilot','run_retention_v20.py main','predict_v20.py',
        'tables_v20.py','check_v20.py','fine_v20.py','plot_v20.py','verify_v20.py')
    foreach ($job in $jobs) {
        $parts = ("scripts/" + $job).Split(' ')
        python @parts
        if ($LASTEXITCODE -ne 0) { throw "Failed $job" }
    }
} finally {
    Pop-Location
}
