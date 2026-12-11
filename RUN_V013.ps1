param(
    [string]$Downloads = "$env:USERPROFILE\Downloads",
    [int]$Threads = 2,
    [switch]$SkipExternal,
    [switch]$SkipNazario,
    [string]$RealTrain = '',
    [string]$RealTrainManifest = '',
    [string]$RealExternal = '',
    [string]$RealExternalManifest = ''
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = Join-Path $Downloads 'MailSense_Acceptance_20261206_154800\MailSense_v0.5\.venv\Scripts\python.exe'
$v09 = Join-Path $Downloads 'MailSense_V09_20261206_223942\MailSense_v0.9'
$v10 = Join-Path $Downloads 'MailSense_V010_20261207_160340\MailSense_v0.10'
$v011a = Join-Path $Downloads 'MailSense_V011A_20261207_174308\MailSense_v0.11a'
$v011b = Join-Path $Downloads 'MailSense_V011B_20261207_184002\MailSense_v0.11b'
$embed = Join-Path $v09 'model_assets\embedding'
$reference = Join-Path $v09 'model_assets\dataset\df.csv'
$prepared = Join-Path $v011a 'research_data\v011a'
$topic = Join-Path $v011b 'research_runs\topic_v011b'
$baseline = Join-Path $v10 'research_runs\phishing_30k'
$run = Join-Path $PSScriptRoot 'research_runs\consolidated_v013'
$public = Join-Path $PSScriptRoot 'public_data\english_v013'
if ($Threads -lt 1 -or $Threads -gt [Environment]::ProcessorCount) { throw 'Invalid thread budget.' }
foreach ($p in @($python,$embed,$reference,"$prepared\records.json","$prepared\splits.json","$prepared\report.json","$topic\report.json","$topic\embedding_cache","$baseline\report.json","$baseline\research_model.joblib","$baseline\embedding_cache")) {
    if (!(Test-Path -LiteralPath $p)) { throw "Required resource missing: $p" }
}
foreach ($line in Get-Content '.\MANIFEST.sha256') {
    $parts = $line -split '  ', 2
    $path = Join-Path $PSScriptRoot $parts[1]
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing source file: $path" }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $parts[0]) { throw "Source integrity failure: $path" }
}
Write-Host 'V0.13 FILE MANIFEST PASS' -ForegroundColor Green
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = "$Threads"
$env:MKL_NUM_THREADS = "$Threads"
$env:OPENBLAS_NUM_THREADS = "$Threads"
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency consistency failed.' }
& $python -m unittest discover -v
if ($LASTEXITCODE -ne 0) { throw 'Regression suite failed.' }
Write-Host 'V0.13 REGRESSION PASS' -ForegroundColor Green
$externalAvailable = !$SkipExternal
if ($externalAvailable) {
    $acq = @('--acquire',$public)
    if ($SkipNazario) { $acq += '--skip-nazario' }
    $ok = $false
    for ($i=1; $i -le 3; $i++) {
        & $python english_data_v013.py @acq
        if ($LASTEXITCODE -eq 0) { $ok = $true; break }
        if ($i -lt 3) { Start-Sleep -Seconds 10 }
    }
    if (!$ok -and !$SkipNazario) {
        Write-Warning 'Full acquisition failed; trying verified Zenodo-only challenge.'
        & $python english_data_v013.py --acquire "$public" --skip-nazario
        if ($LASTEXITCODE -eq 0) { $ok = $true; $SkipNazario = $true }
    }
    if (!$ok) { $externalAvailable = $false; Write-Warning 'English benchmark acquisition failed. External stage skipped explicitly; rerun after network recovery.' }
}
$args13 = @('--profile','background','--threads',"$Threads",'--','--prepared',$prepared,'--topic-run',$topic,'--embedding-dir',$embed,'--baseline',$baseline,'--reference',$reference,'--output',$run,'--public-root',$public)
if (!$externalAvailable) { $args13 += '--skip-external' }
if ($SkipNazario) { $args13 += '--skip-nazario' }
if ($RealTrain -or $RealTrainManifest) {
    if (!$RealTrain -or !$RealTrainManifest) { throw 'RealTrain and RealTrainManifest must be supplied together.' }
    $args13 += @('--real-train',$RealTrain,'--real-train-manifest',$RealTrainManifest)
}
if ($RealExternal -or $RealExternalManifest) {
    if (!$RealExternal -or !$RealExternalManifest) { throw 'RealExternal and RealExternalManifest must be supplied together.' }
    $args13 += @('--real-external',$RealExternal,'--real-external-manifest',$RealExternalManifest)
}
& $python cpu_v013.py @args13
if ($LASTEXITCODE -ne 0) { throw 'V0.13 research execution failed; existing cache checkpoints retained.' }
Write-Host 'V0.13 RESEARCH EXECUTION PASS (check per-stage status)' -ForegroundColor Green
Get-Content "$run\report.json"
