# Runs the whole classical-CV PPE pipeline end to end by executing the notebooks in order (Windows PowerShell).
# Each notebook is executed in place, so its outputs are saved inside the .ipynb.
# Usage (from the construction-ppe-images folder):  .\run_all.ps1            # full run
#                                                   .\run_all.ps1 -SkipTuning
param([switch]$SkipTuning)
$ErrorActionPreference = "Stop"
$py = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
Push-Location (Join-Path $PSScriptRoot "notebooks")
try {
    $steps = @("01_prepare_labels.ipynb")
    if (-not $SkipTuning) { $steps += "02_tune_segmentation.ipynb" }
    $steps += @("03_segmentation_overlays.ipynb", "04_extract_crops.ipynb", "05_extract_features.ipynb",
                "06_train_models.ipynb", "07_evaluate.ipynb", "08_infer.ipynb")
    foreach ($s in $steps) {
        Write-Host "=== $s ===" -ForegroundColor Cyan
        & $py -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 $s
        if ($LASTEXITCODE -ne 0) { throw "$s failed with exit code $LASTEXITCODE" }
    }
} finally { Pop-Location }
