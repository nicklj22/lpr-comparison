# Build LPRNet character labels from ds30, ds31, and OCR-on-ds25-29.
# Run this when the GPU is available (plug into AC) — the OCR step is the
# expensive one (~5–10 min on RTX 4060, ~30 min on CPU).
#
# Outputs all converge in data/lpr_crops/:
#   labels_ds30.csv   ds30 filename-parsed plates
#   labels_ds31.csv   ds31 label-file plates
#   labels_ocr.csv    ds25-29 OCR proposals (some verified=true via filename fast-path)
#
# After this, run `python -m src.lprnet_data.verify_helper` to generate the
# review HTML, then `python -m src.lprnet_data.build_dataset` to produce the
# final master labels.csv.

param(
    [switch]$NoGpu,
    [int]$Limit = 0
)

$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\.."

Write-Host "[lpr-labels] 1/3  parse ds30 filenames..."
python -m src.data.parse_ds30_filenames

Write-Host "[lpr-labels] 2/3  parse ds31 label files..."
python -m src.data.parse_ds31_labels

Write-Host "[lpr-labels] 3/3  OCR ds25-29 train+val (this is the slow step)..."
$ocrArgs = @()
if ($NoGpu)    { $ocrArgs += "--no-gpu" }
if ($Limit -gt 0) { $ocrArgs += "--limit"; $ocrArgs += $Limit }
python -m src.lprnet_data.ocr_label @ocrArgs

Write-Host ""
Write-Host "[lpr-labels] DONE. Next:"
Write-Host "  python -m src.lprnet_data.verify_helper"
Write-Host "  # open data/lpr_crops/verify_index.html, edit verify_overrides.csv"
Write-Host "  python -m src.lprnet_data.build_dataset"
