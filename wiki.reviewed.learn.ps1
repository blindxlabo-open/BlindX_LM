param(
    [string]$Python = $env:BLINDX_TRAIN_PYTHON,
    [int]$Epochs = 30,
    [int]$BatchSize = 32,
    [int]$CheckpointBatchSize = $BatchSize,
    [string]$Data = "datasets/wiki/jawiki-reviewed-training-v1",
    [string]$Epoch3Readings,
    [string]$InitModel,
    [string]$Working = "runs/wikiReviewedAlternating8060S"
)
$ErrorActionPreference = "Stop"
Push-Location $PSScriptRoot
try {
    if (-not $Python) {
        $localRocm = Join-Path $env:USERPROFILE "Documents/Codex/2026-09-07/bl/BlindX/work/python-rocm/Scripts/python.exe"
        if (Test-Path ".venv/Scripts/python.exe") { $Python = ".venv/Scripts/python.exe" }
        elseif (Test-Path $localRocm) { $Python = $localRocm }
        else { $Python = "python" }
    }
    if (-not (Test-Path -LiteralPath "$Data/manifest.json")) { throw "Reviewed data is still being prepared: $Data" }
    $manifest = Get-Content -LiteralPath "$Data/manifest.json" -Raw | ConvertFrom-Json
    if ($manifest.training_format -notin @("alternating_context_v1","alternating_full_text_v1")) { throw "Incompatible training format" }
    if ($manifest.training_format -eq "alternating_full_text_v1") {
        if ($Epoch3Readings) { throw "Reading corrections are already baked into this dataset" }
        if (-not $PSBoundParameters.ContainsKey('Working')) { $Working = "runs/$((Get-Item -LiteralPath $Data).Name)" }
    }
    $env:HF_HUB_OFFLINE="1"
    $env:TRANSFORMERS_OFFLINE="1"
    $env:HF_HUB_DISABLE_TELEMETRY="1"
    & $Python -c "import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'CUDA or ROCm GPU with BF16 required'; print(torch.cuda.get_device_name(0))"
    if ($LASTEXITCODE -ne 0) { throw "GPU preflight failed" }
    $readingArgs = @()
    if ($Epoch3Readings) { $readingArgs = @('--epoch3_readings', (Resolve-Path -LiteralPath $Epoch3Readings).Path) }
    if ($InitModel) { $readingArgs += @('--init_model', $InitModel) }
    & $Python -m kana2kanji.learn @readingArgs --train_df "$Data/train" --test_df "$Data/val" --group_by_length --bf16 --local_only --device_id 0 --checkpoint_batch_size $CheckpointBatchSize --random_seed 70 --lr_decay_ratio 0.95 --working_dir $Working wikiReviewed $Epochs $BatchSize 1e-5
    if ($LASTEXITCODE -ne 0) { throw "Training failed with exit code $LASTEXITCODE" }
} finally { Pop-Location }
