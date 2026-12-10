@echo off
setlocal

set "PROJECT_ROOT=%~dp0.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
pushd "%PROJECT_ROOT%" >nul
if errorlevel 1 (
    echo ERROR: Could not enter the project directory.
    exit /b 1
)

set "PYTHON=%PROJECT_ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo ERROR: Project Python environment not found: %PYTHON%
    echo Run .\scripts\setup-project.cmd first.
    exit /b 1
)

if not defined RESEARCHMIND_GGUF_MODEL (
    if exist "%PROJECT_ROOT%\.researchmind-model-path" (
        set /p "RESEARCHMIND_GGUF_MODEL="<"%PROJECT_ROOT%\.researchmind-model-path"
    ) else (
        set "RESEARCHMIND_GGUF_MODEL=%PROJECT_ROOT%\models\Qwen3-1.7B-Q4_K_M.gguf"
    )
)
if not exist "%RESEARCHMIND_GGUF_MODEL%" (
    echo ERROR: GGUF model not found: %RESEARCHMIND_GGUF_MODEL%
    echo Run .\scripts\setup-project.cmd -ModelPath "C:\path\to\model.gguf".
    exit /b 1
)

if not defined RESEARCHMIND_LLM_N_CTX set "RESEARCHMIND_LLM_N_CTX=2048"
if not defined RESEARCHMIND_LLM_MAX_TOKENS set "RESEARCHMIND_LLM_MAX_TOKENS=256"
set "RESEARCHMIND_API_URL=http://127.0.0.1:8000"

if defined RESEARCHMIND_EXTRA_PYTHONPATH (
    if defined PYTHONPATH (
        set "PYTHONPATH=%RESEARCHMIND_EXTRA_PYTHONPATH%;%PYTHONPATH%"
    ) else (
        set "PYTHONPATH=%RESEARCHMIND_EXTRA_PYTHONPATH%"
    )
) else if exist "C:\rm-deps" (
    if defined PYTHONPATH (
        set "PYTHONPATH=C:\rm-deps;%PYTHONPATH%"
    ) else (
        set "PYTHONPATH=C:\rm-deps"
    )
)

call :check_api
if not errorlevel 1 goto api_ready

netstat -ano | findstr /R /C:":8000 .*LISTENING" >nul
if errorlevel 1 (
    echo Starting ResearchMind API...
    start "ResearchMind API" /D "%PROJECT_ROOT%" "%PYTHON%" -m uvicorn researchmind.api.main:app --host 127.0.0.1 --port 8000
) else (
    echo Waiting for the API already using port 8000...
)

call :wait_api
if errorlevel 1 (
    echo ERROR: API did not become ready with the corpus indexes.
    echo Check the ResearchMind API window for errors.
    exit /b 1
)

:api_ready
echo API ready with both corpus indexes.

call :check_ui
if errorlevel 1 (
    netstat -ano | findstr /R /C:":8501 .*LISTENING" >nul
    if errorlevel 1 (
        echo Starting ResearchMind UI...
        start "ResearchMind UI" /D "%PROJECT_ROOT%" "%PYTHON%" -m streamlit run "%PROJECT_ROOT%\researchmind\ui\streamlit_app.py" --server.headless true --server.port 8501 --global.developmentMode false
    ) else (
        echo Waiting for the UI already using port 8501...
    )
    call :wait_ui
    if errorlevel 1 (
        echo ERROR: ResearchMind UI did not respond on port 8501.
        exit /b 1
    )
)

echo ResearchMind is ready at http://127.0.0.1:8501
start "" "http://127.0.0.1:8501"
popd >nul
exit /b 0

:check_api
powershell.exe -NoProfile -Command "try { $health = Invoke-RestMethod 'http://127.0.0.1:8000/health' -TimeoutSec 3; if ($health.status -eq 'ok' -and $health.models_loaded -and $health.indexes.bm25 -gt 0 -and $health.indexes.faiss -gt 0) { exit 0 } } catch {}; exit 1"
exit /b %ERRORLEVEL%

:wait_api
for /L %%I in (1,1,120) do (
    call :check_api
    if not errorlevel 1 exit /b 0
    powershell.exe -NoProfile -Command "Start-Sleep -Seconds 2" >nul
)
exit /b 1

:check_ui
curl.exe --silent --fail --max-time 3 "http://127.0.0.1:8501/" 2>nul | findstr /I /C:"Streamlit" >nul
exit /b %ERRORLEVEL%

:wait_ui
for /L %%I in (1,1,30) do (
    call :check_ui
    if not errorlevel 1 exit /b 0
    powershell.exe -NoProfile -Command "Start-Sleep -Seconds 2" >nul
)
exit /b 1
