@echo off
setlocal

set "PROJECT_ROOT=%~dp0.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
set "RESEARCHMIND_PROJECT_ROOT=%PROJECT_ROOT%"

powershell.exe -NoProfile -Command "$root = [regex]::Escape($env:RESEARCHMIND_PROJECT_ROOT); $targets = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match $root -and (($_.CommandLine -match 'uvicorn\s+researchmind\.api\.main:app' -and $_.CommandLine -match '--port\s+8000') -or ($_.CommandLine -match 'streamlit\s+run' -and $_.CommandLine -match 'researchmind\\ui\\streamlit_app\.py' -and $_.CommandLine -match '--server\.port\s+8501')) }; if (-not $targets) { Write-Output 'No ResearchMind API or UI processes found.'; exit 0 }; foreach ($process in $targets) { Stop-Process -Id $process.ProcessId -Force -ErrorAction Stop }; Start-Sleep -Seconds 2; $listeners = Get-NetTCPConnection -State Listen -LocalPort 8000,8501 -ErrorAction SilentlyContinue; if ($listeners) { $listeners | Select-Object LocalPort, OwningProcess; exit 1 }; Write-Output 'ResearchMind API and UI stopped; ports 8000 and 8501 are free.'"
exit /b %ERRORLEVEL%
