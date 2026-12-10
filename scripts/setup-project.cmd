@echo off
setlocal
set "SETUP_SCRIPT=%~dp0setup-project.ps1"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SETUP_SCRIPT%" %*
exit /b %ERRORLEVEL%
