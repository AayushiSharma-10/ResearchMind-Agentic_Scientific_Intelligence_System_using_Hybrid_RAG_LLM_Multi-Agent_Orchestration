#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$ModelPath,
    [switch]$SkipDependencyInstall
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot

try {
    $python = Join-Path $repoRoot ".venv\Scripts\python.exe"

    if (-not (Test-Path $python)) {
        if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
            throw "Python 3.12 was not found. Install Python 3.12 with the Python Launcher, then retry."
        }
        & py -3.12 -m venv (Join-Path $repoRoot ".venv")
        if ($LASTEXITCODE -ne 0) {
            throw "Could not create the virtual environment with Python 3.12."
        }
    }

    $pythonVersion = & $python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
    if ($LASTEXITCODE -ne 0 -or $pythonVersion -ne "3.12") {
        throw "The project environment must use Python 3.12; found '$pythonVersion'. Recreate .venv with Python 3.12."
    }

    if (-not $SkipDependencyInstall) {
        Write-Host "Installing ResearchMind and development dependencies..."
        & $python -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) {
            throw "Could not upgrade pip."
        }

        & $python -m pip install -e ".[dev]"
        if ($LASTEXITCODE -ne 0) {
            throw "Could not install ResearchMind dependencies."
        }

        Write-Host "Installing the Windows CPU build of llama-cpp-python..."
        & $python -m pip install --only-binary=:all: llama-cpp-python --extra-index-url "https://abetlen.github.io/llama-cpp-python/whl/cpu"
        if ($LASTEXITCODE -ne 0) {
            throw "Could not install the llama-cpp-python CPU wheel. Check the Python version and network connection."
        }
    }

    if ([string]::IsNullOrWhiteSpace($ModelPath)) {
        $defaultModel = Join-Path $repoRoot "models\Qwen3-1.7B-Q4_K_M.gguf"
        $availableModels = @(Get-ChildItem (Join-Path $repoRoot "models") -Filter "*.gguf" -File -ErrorAction SilentlyContinue)
        if (Test-Path $defaultModel) {
            $ModelPath = $defaultModel
        }
        elseif ($availableModels.Count -eq 1) {
            $ModelPath = $availableModels[0].FullName
        }
        else {
            $ModelPath = Read-Host "Enter the full path to your local GGUF model file"
        }
    }

    if ([string]::IsNullOrWhiteSpace($ModelPath)) {
        throw "A local GGUF model is required. Re-run with -ModelPath 'C:\path\to\model.gguf'."
    }
    if (-not [IO.Path]::IsPathRooted($ModelPath)) {
        $ModelPath = Join-Path $repoRoot $ModelPath
    }
    if (-not (Test-Path $ModelPath -PathType Leaf)) {
        throw "GGUF model file not found: $ModelPath"
    }
    if ([IO.Path]::GetExtension($ModelPath) -ine ".gguf") {
        throw "The local model must be a GGUF file: $ModelPath"
    }

    $modelPathFile = Join-Path $repoRoot ".researchmind-model-path"
    [IO.File]::WriteAllText(
        $modelPathFile,
        ([IO.Path]::GetFullPath($ModelPath) + [Environment]::NewLine),
        ([System.Text.UTF8Encoding]::new($false))
    )
    Write-Host "Saved local model path to .researchmind-model-path."

    $chunksPath = Join-Path $repoRoot "data\processed\chunks.jsonl"
    if (-not (Test-Path $chunksPath -PathType Leaf)) {
        throw "Processed corpus not found. Run 'python -m researchmind collect' and 'python -m researchmind process' first."
    }

    $bm25Path = Join-Path $repoRoot "data\indexes\bm25.pkl"
    $faissPath = Join-Path $repoRoot "data\indexes\faiss_store.npz"
    if (-not (Test-Path $bm25Path -PathType Leaf) -or -not (Test-Path $faissPath -PathType Leaf)) {
        Write-Host "Building search indexes from the prepared corpus..."
        & $python -m researchmind index
        if ($LASTEXITCODE -ne 0) {
            throw "Could not build the corpus indexes."
        }
    }

    Write-Host ""
    Write-Host "Setup complete."
    Write-Host "Start ResearchMind with: .\scripts\run-project.cmd"
    Write-Host "Indexing or first startup may download the embedding and reranker models."
}
finally {
    Pop-Location
}
