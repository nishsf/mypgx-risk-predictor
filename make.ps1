<#
.SYNOPSIS
    Windows PowerShell equivalent of the Makefile, for machines without GNU make.

.DESCRIPTION
    Mirrors every Makefile target one-for-one so the documented workflow
    (install, lint, typecheck, test, etl, simulate, ..., all, clean) works
    identically on Windows.

.EXAMPLE
    .\make.ps1 install
    .\make.ps1 lint
    .\make.ps1 test
#>
[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet('help', 'install', 'freeze', 'lint', 'typecheck', 'test',
        'coverage', 'check-data', 'etl', 'simulate', 'polypharmacy', 'train',
        'explain', 'policy', 'report', 'api', 'app', 'all', 'docker',
        'docker-down', 'clean')]
    [string]$Target = 'help',

    # Base interpreter used to create the virtualenv. Python 3.13 is the default
    # because lightgbm/xgboost/shap wheel coverage is most complete there.
    [string]$BasePython = 'py -3.13'
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot

$venv = Join-Path $PSScriptRoot '.venv'
$py = Join-Path $venv 'Scripts\python.exe'
$pip = Join-Path $venv 'Scripts\pip.exe'
$mypgx = Join-Path $venv 'Scripts\mypgx.exe'

function Assert-Venv {
    if (-not (Test-Path $py)) {
        throw "Virtualenv not found at $venv. Run: .\make.ps1 install"
    }
}

function Invoke-Step {
    param([string]$Exe, [string[]]$Args)
    & $Exe @Args
    if ($LASTEXITCODE -ne 0) { throw "FAILED (exit $LASTEXITCODE): $Exe $($Args -join ' ')" }
}

switch ($Target) {
    'help' {
        @'
MyPGx Risk Predictor — available targets

  install       Create .venv and install requirements + the package (editable)
  freeze        Regenerate requirements.lock.txt with exact pins
  lint          ruff check .
  typecheck     mypy src/mypgx
  test          pytest with coverage
  coverage      pytest with coverage, and enforce the Phase 9 gates
  check-data    Phase 1: verify input files are present and valid
  etl           Phase 2: build the Parquet + DuckDB warehouse
  simulate      Phase 3: Hardy-Weinberg Monte Carlo cohorts and risk-gap tables
  polypharmacy  Phase 4: cumulative regimen risk
  train         Phase 5: train and calibrate the actionability classifiers
  explain       Phase 5: SHAP global and local explanations
  policy        Phase 6: National Screening Priority Index
  report        Phase 10: refresh the README figures in docs/figures
  docker        Phase 10: docker compose up -d --build
  docker-down   Phase 10: docker compose down -v
  api           Phase 7: serve the FastAPI app on :8000
  app           Phase 8: serve the Streamlit dashboard on :8501
  all           Run the entire pipeline end to end
  clean         Remove generated artifacts and caches
'@ | Write-Output
    }
    'install' {
        $parts = $BasePython -split ' '
        Invoke-Step $parts[0] (@($parts[1..($parts.Count - 1)]) + @('-m', 'venv', $venv))
        Invoke-Step $pip @('install', '--upgrade', 'pip')
        Invoke-Step $pip @('install', '-r', 'requirements.txt')
        Invoke-Step $pip @('install', '-e', '.')
    }
    'freeze' {
        Assert-Venv
        & $pip freeze --exclude-editable | Out-File -FilePath 'requirements.lock.txt' -Encoding utf8
    }
    'lint' { Assert-Venv; Invoke-Step $py @('-m', 'ruff', 'check', '.') }
    'typecheck' { Assert-Venv; Invoke-Step $py @('-m', 'mypy', 'src/mypgx') }
    'test' {
        Assert-Venv
        Invoke-Step $py @('-m', 'pytest', '-q', '--cov=src/mypgx', '--cov-report=term-missing')
    }
    'coverage' {
        # The Phase 9 gates. coverage.py applies fail_under globally, so the
        # statistical core's 95% threshold is enforced per package here.
        Assert-Venv
        Invoke-Step $py @('-m', 'pytest', '-q', '--cov=src/mypgx', '--cov-report=term-missing')
        Write-Host '--- statistical core: the gate is 95%, not 85% ---'
        foreach ($package in @('simulation', 'polypharmacy', 'policy')) {
            Invoke-Step $py @('-m', 'coverage', 'report', "--include=*/$package/*", '--fail-under=95')
        }
    }
    'docker' {
        Invoke-Step 'docker' @('compose', 'up', '-d', '--build')
        Write-Host 'api -> http://127.0.0.1:8000/docs   app -> http://127.0.0.1:8501'
    }
    'docker-down' {
        Invoke-Step 'docker' @('compose', 'down', '-v')
    }
    'api' {
        Assert-Venv
        Invoke-Step $py @('-m', 'uvicorn', 'mypgx.api.main:app', '--host', '127.0.0.1',
            '--port', '8000', '--reload')
    }
    'app' { Assert-Venv; Invoke-Step $py @('-m', 'streamlit', 'run', 'app/streamlit_app.py') }
    'clean' {
        foreach ($p in @('.pytest_cache', '.mypy_cache', '.ruff_cache', 'htmlcov', '.coverage')) {
            if (Test-Path $p) { Remove-Item -Recurse -Force $p }
        }
        Get-ChildItem -Recurse -Directory -Filter '__pycache__' |
            Remove-Item -Recurse -Force
        foreach ($d in @('data/processed', 'outputs/figures', 'outputs/tables',
                'outputs/models', 'outputs/reports')) {
            if (Test-Path $d) {
                Get-ChildItem -Path $d -Force -Exclude '.gitkeep' | Remove-Item -Recurse -Force
            }
        }
    }
    default {
        # check-data | etl | simulate | polypharmacy | train | explain | policy
        # | report | all
        Assert-Venv
        Invoke-Step $mypgx @($Target)
    }
}
