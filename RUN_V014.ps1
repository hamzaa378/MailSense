param([string]$Downloads="$env:USERPROFILE\Downloads",[int]$Threads=2,[switch]$SkipAcquisition)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
$python=Join-Path $Downloads 'MailSense_Acceptance_20261206_154800\MailSense_v0.5\.venv\Scripts\python.exe'
$v09=Join-Path $Downloads 'MailSense_V09_20261206_223942\MailSense_v0.9'
$v10=Join-Path $Downloads 'MailSense_V010_20261207_160340\MailSense_v0.10'
$v011a=Join-Path $Downloads 'MailSense_V011A_20261207_174308\MailSense_v0.11a'
$v13=Join-Path $Downloads 'MailSense_v0.13'
$embed=Join-Path $v09 'model_assets\embedding'
$reference=Join-Path $v09 'model_assets\dataset\df.csv'
$prepared=Join-Path $v011a 'research_data\v011a'
$baseline=Join-Path $v10 'research_runs\phishing_30k'
$previous=Join-Path $v13 'research_runs\consolidated_v013'
$previousPublic=Join-Path $v13 'public_data\english_v013'
$public=Join-Path $PSScriptRoot 'public_data\english_v014'
$run=Join-Path $PSScriptRoot 'research_runs\consolidated_v014'
if ($Threads -lt 1 -or $Threads -gt [Environment]::ProcessorCount) { throw 'Invalid thread budget' }
foreach ($p in @($python,$embed,$reference,"$prepared\records.json","$prepared\splits.json","$prepared\report.json","$baseline\report.json","$baseline\research_model.joblib","$baseline\embedding_cache","$previous\report.json","$previous\english_external_cache","$previous\english_topic_cache","$previous\english_topics.joblib","$previousPublic\PROVENANCE.json","$previousPublic\Phishing_validation_emails_v3.csv","$previousPublic\phishing_v3_metadata.csv","$previousPublic\phishing-2025")) {
    if (!(Test-Path -LiteralPath $p)) { throw "Required resource missing: $p" }
}
foreach ($line in Get-Content '.\MANIFEST.sha256') {
    $parts=$line -split '  ',2
    $path=Join-Path $PSScriptRoot $parts[1]
    if (!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing source file: $path" }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $parts[0]) { throw "Source integrity failure: $path" }
}
Write-Host 'V0.14 FILE MANIFEST PASS' -ForegroundColor Green
$env:CUDA_VISIBLE_DEVICES='-1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OMP_NUM_THREADS="$Threads"
$env:MKL_NUM_THREADS="$Threads"
$env:OPENBLAS_NUM_THREADS="$Threads"
$env:NUMEXPR_NUM_THREADS="$Threads"
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency consistency failed' }
& $python -m unittest discover -v
if ($LASTEXITCODE -ne 0) { throw 'Regression suite failed' }
Write-Host 'V0.14 REGRESSION PASS' -ForegroundColor Green
if (!$SkipAcquisition) {
    & $python english_data_v014.py --acquire "$public"
    if ($LASTEXITCODE -ne 0) { throw 'Public acquisition failed unexpectedly' }
}
& $python cpu_v014.py --profile background --threads $Threads -- --prepared "$prepared" --embedding-dir "$embed" --baseline "$baseline" --reference "$reference" --output "$run" --public-root "$public" --v013-run "$previous" --v013-public "$previousPublic"
if ($LASTEXITCODE -ne 0) { throw 'V0.14 research execution failed' }
$r=Get-Content "$run\report.json" -Raw | ConvertFrom-Json
if ($r.status -ne 'COMPLETE') { throw 'Research report incomplete' }
Write-Host 'V0.14 EXECUTION COMPLETE (not a model quality approval)' -ForegroundColor Green
Write-Host "Report: $run\report.json"
