<#
.SYNOPSIS
    Windows/PowerShell port of run_experiments.sh.

.DESCRIPTION
    Run all 12 synthetic configurations and summarize their results.
    Archives, logs, summaries and figures are written under output/synthetic/.

    Same runs, same order and same file names as the bash script. Windows needs
    three deviations, all handled here:

      * the interpreter is .venv\Scripts\python.exe, not .venv/bin/python;
      * PYTHONUTF8=1 is set, because the scripts print τ, α and ≻ and the
        default cp1252 console encoding raises UnicodeEncodeError;
      * logs are written through Start-Process redirection, which keeps the
        bytes UTF-8, and stderr is appended to the same .log (the equivalent of
        2>&1). PowerShell 5.1's ">" would re-encode the log as UTF-16.

.PARAMETER Workers
    Worker processes per run (default: $env:WORKERS, else 4).

.PARAMETER DryRun
    Print the commands without running anything.

.PARAMETER SmokeTest
    Fast end-to-end check of the whole pipeline: 2 profiles per point and 10
    calibration samples for every run, with all outputs under output/synthetic/smoke/
    so the full results are left untouched.

.PARAMETER SimulationsOnly
    Write the synthetic archives without generating summaries or figures.

.EXAMPLE
    .\run_experiments.ps1

.EXAMPLE
    .\run_experiments.ps1 -Workers 8

.EXAMPLE
    .\run_experiments.ps1 -SmokeTest
#>

[CmdletBinding()]
param(
    [int] $Workers = $(if ($env:WORKERS) { [int] $env:WORKERS } else { 4 }),
    [switch] $DryRun,
    [switch] $SmokeTest,
    [switch] $SimulationsOnly
)

$ErrorActionPreference = 'Stop'
$Root = $PSScriptRoot
Set-Location $Root

$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) {
    throw ("Python venv not found at $Python.`n" +
           "Create it first:`n" +
           "  python -m venv .venv`n" +
           "  .venv\Scripts\python -m pip install -r requirements-reproduction.txt -e `".[dev]`"")
}

# One BLAS thread per worker process (the workers already run in parallel).
# UTF-8 mode so τ/α/≻ print instead of raising UnicodeEncodeError.
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

if ($SmokeTest) {
    $OutDir = 'output/synthetic/smoke'
    $RunExtra = @('--n-profiles', '2', '--chunk', '1', '--n-calibration', '10')
} else {
    $OutDir = 'output/synthetic'
    $RunExtra = @()
}
$LogDir = Join-Path (Join-Path $Root $OutDir) 'logs'
if (-not $DryRun) { New-Item -ItemType Directory -Force -Path $LogDir | Out-Null }

$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

function Invoke-Run {
    param(
        [Parameter(Mandatory)][string] $Name,
        [Parameter(Mandatory)][string[]] $PyArgs
    )

    if ($DryRun) {
        Write-Host ("=== {0} (dry run)" -f $Name)
        Write-Host ("    {0} {1}" -f $Python, ($PyArgs -join ' '))
        return
    }

    Write-Host ("=== {0} ({1})" -f $Name, (Get-Date -Format 'HH:mm:ss'))
    $log = Join-Path $LogDir "$Name.log"
    $err = Join-Path $LogDir "$Name.err.tmp"

    # Start-Process takes one argument string; quote anything with spaces.
    $argLine = ($PyArgs | ForEach-Object {
        if ($_ -match '"') { throw "Argument contains a double quote: $_" }
        if ($_ -match '\s') { '"' + $_ + '"' } else { $_ }
    }) -join ' '

    $proc = Start-Process -FilePath $Python -ArgumentList $argLine -WorkingDirectory $Root `
        -RedirectStandardOutput $log -RedirectStandardError $err `
        -NoNewWindow -Wait -PassThru

    # Merge stderr into the log, like "2>&1".
    if (Test-Path $err) {
        if ((Get-Item $err).Length -gt 0) {
            [System.IO.File]::AppendAllText(
                $log, [System.IO.File]::ReadAllText($err, [System.Text.Encoding]::UTF8), $Utf8NoBom)
        }
        Remove-Item $err -Force
    }

    if (Test-Path $log) {
        $tail = Get-Content $log -Tail 1 -Encoding UTF8
        if ($tail) { Write-Host $tail }
    }
    if ($proc.ExitCode -ne 0) {
        throw "Run '$Name' failed with exit code $($proc.ExitCode); see $log"
    }
}

function New-RunArgs {
    param(
        [Parameter(Mandatory)][string] $Culture,
        [Parameter(Mandatory)][string] $N,
        [string] $Sweep = 'tau'
    )
    $a = @('--culture', $Culture, '--n-voters', $N)
    if ($Sweep -ne 'tau') { $a += @('--sweep', $Sweep) }
    $a += @('-o', "$OutDir/experiments_${Culture}_n${N}_${Sweep}.npz")
    return $a + $RunExtra
}

$RunArgs = @('run_experiments.py', '--workers', "$Workers")
$tauCultures = 'ic', 'strict_blocs', 'iwo', 'iwo_blocs'

foreach ($c in $tauCultures) {
    Invoke-Run "${c}_n1000_tau" ($RunArgs + (New-RunArgs -Culture $c -N 1000))
}
foreach ($c in 'ic', 'strict_blocs') {
    Invoke-Run "${c}_n1001_tau" ($RunArgs + (New-RunArgs -Culture $c -N 1001))
}
foreach ($c in 'strict_blocs', 'iwo_blocs') {
    Invoke-Run "${c}_n1000_alpha" ($RunArgs + (New-RunArgs -Culture $c -N 1000 -Sweep 'alpha'))
}
foreach ($c in $tauCultures) {
    Invoke-Run "${c}_n10000_tau" ($RunArgs + (New-RunArgs -Culture $c -N 10000))
}

if ($SimulationsOnly) { return }

Invoke-Run 'summary' @('summarize_experiments.py', '--input',
                      "$OutDir/experiments_*.npz", '--out-dir', $OutDir)

Write-Host ("=== done ({0})" -f (Get-Date -Format 'HH:mm:ss'))
