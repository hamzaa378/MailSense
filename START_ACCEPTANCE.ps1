[CmdletBinding()]
param([switch]$WithMailGuard,[switch]$WithTransformer,[string]$ModelDir,[ValidateSet('cpu','cuda')][string]$Device='cpu')
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$report = Join-Path $PSScriptRoot "acceptance_$stamp.txt"
function Run-Checked {
    param([string]$Exe,[string[]]$ArgList)
    # Windows PowerShell 5.1 can treat redirected native stderr as errors. Preserve exit-code checks.
    $old = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $Exe @ArgList 2>&1 | ForEach-Object { $_.ToString() } | Tee-Object -FilePath $report -Append
        $code = $LASTEXITCODE
    } finally { $ErrorActionPreference = $old }
    if ($code -ne 0) { throw "Command failed ($code): $Exe $($ArgList -join ' '). Report: $report" }
}
if (-not (Test-Path -LiteralPath '.\.venv\Scripts\python.exe')) {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if (-not $launcher) { throw 'Python launcher missing. Install Python 3.11 or 3.12 (64-bit), including Tcl/Tk, then retry.' }
    & $launcher.Source -3.12 -c 'import sys' 2>$null
    if ($LASTEXITCODE -eq 0) { $version = '-3.12' } else { $version = '-3.11' }
    Run-Checked -Exe $launcher.Source -ArgList @($version,'-m','venv','.venv')
}
$python = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
Run-Checked -Exe $python -ArgList @('-c','import sys,sqlite3,tkinter; assert sys.version_info >= (3,11); assert hasattr(sqlite3.Connection,''serialize''); print(sys.version)')
Run-Checked -Exe $python -ArgList @('-m','pip','install','--upgrade','pip')
Run-Checked -Exe $python -ArgList @('-m','pip','install','-r','requirements.txt','-r','requirements-boost.txt','torch>=2.6,<3')
if ($WithMailGuard) { Run-Checked -Exe $python -ArgList @('-m','pip','install','-r','requirements-mailguard.txt') }
if ($WithTransformer -or $ModelDir) { Run-Checked -Exe $python -ArgList @('-m','pip','install','-r','requirements-transformer.txt') }
Run-Checked -Exe $python -ArgList @('-m','pip','check')
Run-Checked -Exe $python -ArgList @('-m','unittest','discover','-v')
$acceptArgs = @('acceptance.py')
if ($WithMailGuard) { $acceptArgs += '--require-mailguard' }
if ($ModelDir) { $acceptArgs += @('--model-dir',$ModelDir,'--device',$Device) }
Run-Checked -Exe $python -ArgList $acceptArgs
Write-Host "Offline acceptance completed. Report: $report" -ForegroundColor Green
Write-Host 'Live OAuth and graphical acceptance are separate. No live mail was accessed.'
