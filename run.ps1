$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $runner = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    if (!(Test-Path $runner)) { throw 'Run setup.ps1 first.' }
    $venvWorks = $false
    try {
        & $runner -c "import sys" 
        $venvWorks = $LASTEXITCODE -eq 0
    } catch {
        Write-Verbose 'Virtual environment launcher unavailable.'
    }
    if (!$venvWorks) {
        $line = Get-Content '.venv/pyvenv.cfg' | Where-Object { $_ -match '^home\s*=' } | Select-Object -First 1
        if (!$line) { throw 'Python installation path is missing from pyvenv.cfg.' }
        $runner = Join-Path (($line -split '=', 2)[1].Trim()) 'python.exe'
        $env:PYTHONPATH = Join-Path $PSScriptRoot '.venv/Lib/site-packages'
        $env:PYTHONNOUSERSITE = '1'
    }
    & $runner main.py @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}

