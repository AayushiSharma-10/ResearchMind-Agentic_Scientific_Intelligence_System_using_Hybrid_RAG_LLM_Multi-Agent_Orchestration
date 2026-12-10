#Requires -Version 5.1
<#
.SYNOPSIS
    Stop every ResearchMind FastAPI backend process.

.DESCRIPTION
    Kills any Python process running `uvicorn researchmind.api.main:app`
    (including orphans left behind by `--reload`) and anything still
    listening on the port. Streamlit is not touched.
#>
[CmdletBinding()]
param(
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$stopped = @()

$listener = netstat -ano | Select-String ":$Port\s+.*LISTENING"
if ($listener) {
    $stopped += [int](($listener -split '\s+')[-1])
}

$targets = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'uvicorn\s+researchmind\.api\.main:app' } |
    Select-Object -ExpandProperty ProcessId

$stopped += $targets
$stopped = $stopped | Sort-Object -Unique

if (-not $stopped) {
    Write-Host "No ResearchMind backend is running."
    exit 0
}

foreach ($processId in $stopped) {
    Write-Host "Stopping backend PID $processId..."
    Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
}

Start-Sleep -Seconds 1
if (netstat -ano | Select-String ":$Port\s+.*LISTENING") {
    Write-Host "Port $Port is still in use."
    exit 1
}

Write-Host "Backend stopped."
