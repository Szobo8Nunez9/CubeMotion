param([string]$Python)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (!(Get-Command uv -ErrorAction SilentlyContinue)) {
        throw 'Install uv (https://docs.astral.sh/uv/) or create a Python 3.12 venv and use pip as described in README.md.'
    }
    $env:UV_CACHE_DIR = Join-Path $PSScriptRoot '.uv-cache'
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot '.python'
    if (!$Python) {
        uv python install 3.12 --no-bin
        if ($LASTEXITCODE -ne 0) { throw 'Project-local Python installation failed.' }
        $Python = uv python find --managed-python 3.12
        if ($LASTEXITCODE -ne 0) { throw 'Project-local Python was not found.' }
    }
    if (!(Test-Path '.venv/pyvenv.cfg')) {
        uv venv --python $Python --no-python-downloads
        if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
    }
    $runner = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    $venvWorks = $false
    try {
        & $runner --version
        $venvWorks = $LASTEXITCODE -eq 0
    } catch {
        Write-Host 'The virtual environment launcher is unavailable. Using project-local site packages.'
    }
    if ($venvWorks) {
        uv pip install --python $runner -r requirements.txt
    } else {
        uv pip install --python $Python --target .venv/Lib/site-packages -r requirements.txt
        $runner = $Python
        $env:PYTHONPATH = Join-Path $PSScriptRoot '.venv/Lib/site-packages'
        $env:PYTHONNOUSERSITE = '1'
    }
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    & $runner -c "from config import ensure_model; print(ensure_model())"
    if ($LASTEXITCODE -ne 0) { throw 'Official hand model download failed.' }
} finally {
    Pop-Location
}

