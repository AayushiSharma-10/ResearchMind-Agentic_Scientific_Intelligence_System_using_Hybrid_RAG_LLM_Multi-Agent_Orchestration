#Requires -Version 5.1
<#
.SYNOPSIS
    Start the ResearchMind Streamlit frontend.

.DESCRIPTION
    Runs Streamlit in the foreground. The backend must already be running
    (see scripts\start-backend.ps1).
#>
[CmdletBinding()]
param(
    [int]$Port = 8501,
    [string]$ApiUrl = "http://127.0.0.1:8000"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot

$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtual environment not found at $python. Create it with: py -3.12 -m venv .venv"
}

$env:RESEARCHMIND_API_URL = $ApiUrl

try {
    $health = Invoke-RestMethod "$ApiUrl/health" -TimeoutSec 5
    Write-Host "Backend OK at $ApiUrl (models_loaded=$($health.models_loaded))."
}
catch {
    Write-Warning "Backend not reachable at $ApiUrl. Start it first: .\scripts\start-backend.ps1"
}

& $python -m streamlit run (Join-Path $repoRoot "researchmind\ui\streamlit_app.py") --server.port $Port
