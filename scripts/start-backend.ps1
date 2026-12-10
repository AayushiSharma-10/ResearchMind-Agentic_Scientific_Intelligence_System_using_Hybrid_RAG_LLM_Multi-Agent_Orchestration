#Requires -Version 5.1
<#
.SYNOPSIS
    Start the ResearchMind FastAPI backend in the background.

.DESCRIPTION
    Starts uvicorn detached (it keeps running after this terminal closes),
    writes logs to logs\api.out.log and logs\api.err.log, and waits until
    /health reports that the models are loaded.

.EXAMPLE
    .\scripts\start-backend.ps1

.EXAMPLE
    .\scripts\start-backend.ps1 -Restart
#>
[CmdletBinding()]
param(
    [int]$Port = 8000,
    [string]$Model = "models\qwen2.5-3b-instruct.gguf",
    [int]$ContextWindow = 4096,
    [int]$MaxTokens = 512,
    [switch]$Restart
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot

$python = Join-Path $repoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw "Virtual environment not found at $python. Create it with: py -3.12 -m venv .venv"
}
if (-not (Test-Path $Model)) {
    throw "GGUF model not found: $Model"
}

$backendProcesses = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'uvicorn\s+researchmind\.api\.main:app' } |
    Select-Object -ExpandProperty ProcessId
$listener = netstat -ano | Select-String ":$Port\s+.*LISTENING"

if ($listener -or $backendProcesses) {
    if ($Restart) {
        & (Join-Path $PSScriptRoot "stop-backend.ps1") -Port $Port
    }
    else {
        Write-Host "A ResearchMind backend is already running (port $Port)."
        Write-Host "Do not start a second copy; use -Restart to replace it."
        exit 1
    }
}

$logDir = Join-Path $repoRoot "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$outLog = Join-Path $logDir "api.out.log"
$errLog = Join-Path $logDir "api.err.log"

$env:RESEARCHMIND_GGUF_MODEL = $Model
$env:RESEARCHMIND_LLM_N_CTX = "$ContextWindow"
$env:RESEARCHMIND_LLM_MAX_TOKENS = "$MaxTokens"

$process = Start-Process -FilePath $python `
    -ArgumentList "-m", "uvicorn", "researchmind.api.main:app", "--host", "127.0.0.1", "--port", "$Port" `
    -WorkingDirectory $repoRoot `
    -WindowStyle Hidden `
    -PassThru `
    -RedirectStandardOutput $outLog `
    -RedirectStandardError $errLog

Write-Host "Backend starting (PID $($process.Id)). Logs: $outLog"
$deadline = (Get-Date).AddSeconds(180)
while ((Get-Date) -lt $deadline) {
    if ($process.HasExited) {
        Write-Host "Backend exited with code $($process.ExitCode)."
        Get-Content $errLog -Tail 20
        exit 1
    }
    try {
        $health = Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 3
        Write-Host "Backend ready: http://127.0.0.1:$Port"
        Write-Host "models_loaded=$($health.models_loaded) uploads=$($health.indexes.uploads)"
        exit 0
    }
    catch {
        Start-Sleep -Seconds 2
    }
}

Write-Host "Backend did not become ready within 180 seconds. See $errLog"
exit 1
