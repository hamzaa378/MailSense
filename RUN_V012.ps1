param(
    [string]$Downloads = "$env:USERPROFILE\Downloads",
    [string]$SpearCsv = "",
    [int]$Threads = 2,
    [switch]$SkipRomanian,
    [switch]$SkipBenchmark,
    [switch]$Onnx
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = Join-Path $Downloads 'MailSense_Acceptance_20261206_154800\MailSense_v0.5\.venv\Scripts\python.exe'
$v09 = Join-Path $Downloads 'MailSense_V09_20261206_223942\MailSense_v0.9'
$v10 = Join-Path $Downloads 'MailSense_V010_20261207_160340\MailSense_v0.10'
$v011a = Join-Path $Downloads 'MailSense_V011A_20261207_174308\MailSense_v0.11a'
$v011b = Join-Path $Downloads 'MailSense_V011B_20261207_184002\MailSense_v0.11b'
$v011c = Join-Path $Downloads 'MailSense_V011C_20261207_212911\MailSense_v0.11c'
$embed = Join-Path $v09 'model_assets\embedding'
$reference = Join-Path $v09 'model_assets\dataset\df.csv'
$prepared = Join-Path $v011a 'research_data\v011a'
$topic = Join-Path $v011b 'research_runs\topic_v011b'
$baseline = Join-Path $v10 'research_runs\phishing_30k'
$external = Join-Path $v011c 'research_runs\external_v011c'
$run = Join-Path $PSScriptRoot 'research_runs\consolidated_v012'
$ro = Join-Path $PSScriptRoot 'public_data\romanian'
if ($Threads -lt 1 -or $Threads -gt [Environment]::ProcessorCount) { throw 'Invalid thread budget.' }
foreach ($p in @($python,$embed,$reference,"$prepared\records.json","$prepared\splits.json","$prepared\report.json","$topic\report.json","$topic\embedding_cache","$baseline\report.json","$baseline\research_model.joblib","$baseline\embedding_cache","$external\report.json","$external\screen\screened.json","$external\embedding_cache")) {
    if (!(Test-Path -LiteralPath $p)) { throw "Required resource missing: $p" }
}
if (!$SpearCsv) { $SpearCsv = Join-Path $Downloads 'SpearPhishMX_dataset_publico.csv' }
$hasSpear = Test-Path -LiteralPath $SpearCsv -PathType Leaf
if (!$hasSpear) { Write-Warning 'SpearPhishMX public CSV missing; Spanish adaptation will be skipped. Download the v2 public CSV and rerun with -SpearCsv.' }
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
Write-Host 'V0.12 REGRESSION PASS' -ForegroundColor Green
$hasRo = $false
if (!$SkipRomanian) {
    try {
        if (!(Test-Path -LiteralPath "$ro\PROVENANCE.json")) {
            Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue
            Remove-Item Env:TRANSFORMERS_OFFLINE -ErrorAction SilentlyContinue
            $env:HF_HUB_DOWNLOAD_TIMEOUT = '300'
            $env:HF_HUB_ETAG_TIMEOUT = '60'
            $env:HF_HUB_DISABLE_XET = '1'
        }
        for ($i=1; $i -le 3; $i++) {
            & $python research_v012.py --acquire-ro "$ro"
            if ($LASTEXITCODE -eq 0) { $hasRo = $true; break }
            if ($i -lt 3) { Start-Sleep -Seconds 10 }
        }
    } finally { $env:HF_HUB_OFFLINE = '1'; $env:TRANSFORMERS_OFFLINE = '1' }
    if (!$hasRo) { Write-Warning 'Romanian acquisition failed; other experiments will continue. Rerun after resolving acquisition.' }
}
$runArgs = @('--profile','background','--threads',"$Threads",'--','--prepared',$prepared,'--topic-run',$topic,'--embedding-dir',$embed,'--baseline',$baseline,'--external-run',$external,'--reference',$reference,'--output',$run)
if ($hasRo) { $runArgs += @('--romanian-dir',$ro) }
if ($hasSpear) { $runArgs += @('--spear-csv',(Resolve-Path -LiteralPath $SpearCsv).Path) }
if (!$SkipBenchmark) { $runArgs += '--benchmark' }
if ($Onnx) { $runArgs += '--onnx' }
& $python cpu_v012.py @runArgs
if ($LASTEXITCODE -ne 0) { throw 'V0.12 consolidated research failed.' }
Write-Host 'V0.12 RESEARCH EXECUTION PASS (check per-stage status)' -ForegroundColor Green
Get-Content "$run\report.json"
