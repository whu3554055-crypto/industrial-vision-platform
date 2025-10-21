param(
    [switch]$Recreate
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path | Split-Path -Parent
Set-Location $Root

if ($Recreate -and (Test-Path ".venv")) {
    Write-Host "Removing existing .venv ..."
    Remove-Item -Recurse -Force ".venv"
}

if (-not (Test-Path ".venv")) {
    Write-Host "[1/6] Creating .venv with Python 3.12 ..."
    & py -3.12 -m venv .venv
} else {
    Write-Host "[1/6] .venv exists (use -Recreate to rebuild)"
}

Write-Host "[2/6] Activate .venv"
& ".\.venv\Scripts\Activate.ps1"

Write-Host "[3/6] Verify Python version"
python --version

Write-Host "[4/6] Upgrade pip"
python -m pip install -U pip

Write-Host "[5/6] Install CUDA PyTorch (cu121)"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 --force-reinstall

Write-Host "[6/6] Install remaining deps"
pip install -r requirements-local-full.txt

Write-Host ""
Write-Host "Done. Next steps:"
Write-Host "  python scripts\verify_env.py"
Write-Host "  python station_a_defect\scripts\prepare_neu_det.py"
Write-Host "  See OPERATIONS_GUIDE.md for cloud training."
