# Runs the whole classical-CV PPE pipeline end to end (Windows PowerShell).
# Usage (from the construction-ppe-images folder):  .\run_all.ps1            # full run
#                                                   .\run_all.ps1 -SkipTuning
param([switch]$SkipTuning)
$ErrorActionPreference = "Stop"
$py = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
Push-Location (Join-Path $PSScriptRoot "scripts")
try {
    $steps = @("01_prepare_labels.py")
    if (-not $SkipTuning) { $steps += "02_tune_segmentation.py" }
    $steps += @("03_segmentation_overlays.py", "04_extract_crops.py", "05_extract_features.py",
                "06_train_models.py", "07_evaluate.py", "08_infer.py")
    foreach ($s in $steps) {
        Write-Host "=== $s ===" -ForegroundColor Cyan
        & $py -u $s
        if ($LASTEXITCODE -ne 0) { throw "$s failed with exit code $LASTEXITCODE" }
    }
} finally { Pop-Location }
