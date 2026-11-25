<#
.SYNOPSIS
  Builds gtoint_bench, runs it pinned to one P-core and prints the comparison table.
  The one command to benchmark gtoint against libcint.
.EXAMPLE
  tools\run_bench.ps1 -Label after-1e-opt
  tools\run_bench.ps1 -BuildDir build\t-bench -Label x -Compare baseline-prototype
  tools\run_bench.ps1 -Label smoke -Quick -Suite 1e
#>
param(
  [string]$BuildDir = 'build\win-clang-release',
  [string]$Label = 'latest',
  [string]$Suite = 'all',
  [int]$Pin = 2,
  [switch]$Quick,
  [string]$Compare = 'baseline-prototype',   # label of an earlier run to show speed-ups against ('' = none)
  [string]$Filter = ''
)
$ErrorActionPreference = 'Continue'  # native stderr must not abort; exit codes are checked explicitly
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (-not [System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir = Join-Path $Root $BuildDir }
$BuildDir = [System.IO.Path]::GetFullPath($BuildDir)
$build = Join-Path $PSScriptRoot 'build.ps1'

function Invoke-Build {
  & powershell -NoProfile -ExecutionPolicy Bypass -File $build -Preset win-clang-release -BuildDir $BuildDir @args | ForEach-Object { Write-Host $_ }
  return [int]$LASTEXITCODE
}

# GTOINT_BUILD_BENCH defaults to OFF: make sure the build dir's cache has it ON (once per build dir).
$cache = Join-Path $BuildDir 'CMakeCache.txt'
$hasBench = (Test-Path $cache) -and (Select-String -Path $cache -Pattern '^GTOINT_BUILD_BENCH:BOOL=ON' -Quiet)
if (-not $hasBench) {
  if (-not (Test-Path $cache)) {
    Write-Output "configuring $BuildDir (library only first, to create the cache)"
    if ((Invoke-Build -Target gtoint) -ne 0) { exit 1 }
  }
  $cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
  if (-not $cmake) { $cmake = 'C:\Strawberry\c\bin\cmake.exe' }
  $envBin = Join-Path $Root '.mambaenv\env\Library\bin'
  $env:PATH = "$envBin;$(Join-Path $Root '.mambaenv\env');$env:PATH"
  & $cmake -DGTOINT_BUILD_BENCH=ON -S $Root -B $BuildDir 2>&1 | Out-Null
  if ($LASTEXITCODE -ne 0) { Write-Output "FAILED: could not enable GTOINT_BUILD_BENCH in $BuildDir"; exit 1 }
}

if ((Invoke-Build -Target gtoint_bench) -ne 0) { exit 1 }
$exe = Join-Path $BuildDir 'bench\gtoint_bench.exe'
if (-not (Test-Path $exe)) { $exe = Join-Path $BuildDir 'gtoint_bench.exe' }
if (-not (Test-Path $exe)) { Write-Output "FAILED: $exe not built (is libcint available? GTOINT_WITH_LIBCINT_REF)"; exit 1 }

$resDir = Join-Path $Root 'bench\results'
New-Item -ItemType Directory -Force $resDir 2>&1 | Out-Null
$json = Join-Path $resDir "$Label.json"
$a = @('--suite', $Suite, '--json', $json, '--pin', $Pin)
if ($Quick) { $a += '--quick' }
if ($Filter -ne '') { $a += @('--filter', $Filter) }
$logDir = Join-Path $BuildDir 'logs'
New-Item -ItemType Directory -Force $logDir 2>&1 | Out-Null
$log = Join-Path $logDir "bench-$Label.log"
& $exe @a 2>&1 | Tee-Object -FilePath $log | ForEach-Object { Write-Output $_ }
$rc = $LASTEXITCODE
if (-not (Test-Path $json)) { Write-Output "FAILED: no result file (exit code $rc)"; exit 1 }

$py = @('-3.11', (Join-Path $PSScriptRoot 'compare_bench.py'), $json)
$old = Join-Path $resDir "$Compare.json"
if ($Compare -ne '' -and $Compare -ne $Label -and (Test-Path $old)) { $py += $old }
& py @py
if ($rc -ne 0) { Write-Output "bench exit code $rc (checksum mismatch or error; see $log)"; exit $rc }
exit 0
