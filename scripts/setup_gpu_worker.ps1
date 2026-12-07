<#
.SYNOPSIS
  One-time setup of the GPU worker on Windows (NVIDIA GPU, e.g. RTX 4090).

.DESCRIPTION
  1. Creates .venv-gpu with Python 3.11 (uses uv if installed, else the py launcher)
  2. Installs torch 2.5.1 + CUDA 12.4 and the pinned worker dependencies
  3. Clones TripoSR into third_party\TripoSR at the pinned commit
  4. Runs the week-1 GPU check (writes docs\logs\gpu_check_*.json)

  torchmcubes is NOT required: the worker falls back to a scikit-image implementation.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\setup_gpu_worker.ps1
#>
param(
    [string]$TorchIndex = "https://download.pytorch.org/whl/cu124"
)
$ErrorActionPreference = "Stop"
$TripoSRCommit = "107cefdc244c39106fa830359024f6a2f1c78871"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Check($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit $LASTEXITCODE)" } }

Step "Python 3.11 virtual environment (.venv-gpu)"
if (-not (Test-Path ".venv-gpu\Scripts\python.exe")) {
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        uv venv -p 3.11 .venv-gpu; Check "uv venv"
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        py -3.11 -m venv .venv-gpu
        if ($LASTEXITCODE -ne 0) {
            throw "Python 3.11 not found. Install it with: winget install Python.Python.3.11  (or install uv: winget install astral-sh.uv)"
        }
    } else {
        throw "Neither uv nor the py launcher found. Install uv: winget install astral-sh.uv"
    }
}
$Py = Join-Path $Root ".venv-gpu\Scripts\python.exe"
& $Py -m ensurepip --upgrade *> $null
& $Py -m pip install --upgrade pip --quiet; Check "pip upgrade"

Step "torch 2.5.1 (CUDA 12.4)"
& $Py -m pip install "torch==2.5.1" --index-url $TorchIndex; Check "torch install"

Step "Pinned worker dependencies"
& $Py -m pip install -r gpu_worker\requirements-gpu.windows.lock.txt; Check "dependency install"

Step "TripoSR @ $($TripoSRCommit.Substring(0,7))"
if (-not (Test-Path "third_party\TripoSR\.git")) {
    git clone https://github.com/VAST-AI-Research/TripoSR third_party\TripoSR; Check "git clone"
}
git -C third_party\TripoSR fetch origin; Check "git fetch"
git -C third_party\TripoSR checkout --quiet $TripoSRCommit; Check "git checkout"

Step "GPU check"
& $Py -m gpu_worker.metrics.gpu_check
if ($LASTEXITCODE -ne 0) {
    Write-Warning "GPU check did not pass. See the report above (driver? CUDA build of torch?)."
    exit $LASTEXITCODE
}

Write-Host "`nSetup complete. Next:" -ForegroundColor Green
Write-Host "  .venv-gpu\Scripts\python -m gpu_worker.generate_3d --input <photos> --output outputs\week02 --results-csv benchmarks\results\week02.csv"
Write-Host "  (first run downloads ~1.7 GB TripoSR weights from Hugging Face and the rembg model)"
