<#
.SYNOPSIS
  Rebuilds the golden-data generator (gtoint_refgen, needs the libcint reference build) and regenerates
  data/golden. The generator refuses to write (exit code 1) if gtoint and libcint disagree beyond the
  documented criteria. Review the printed agreement statistics before committing new data.
.EXAMPLE
  tools\regen_golden.ps1 -BuildDir D:\x\build-golden
#>
param(
  [string]$BuildDir = '',
  [string]$Preset = 'win-clang-release',
  [string]$OutDir = ''
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if ($BuildDir -eq '') { $BuildDir = Join-Path $Root 'build\regen-golden' }
$BuildDir = [System.IO.Path]::GetFullPath($BuildDir)
if ($OutDir -eq '') { $OutDir = Join-Path $Root 'data\golden' }
$OutDir = [System.IO.Path]::GetFullPath($OutDir)

& powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'build.ps1') -Preset $Preset -BuildDir $BuildDir -Target gtoint_refgen
if ($LASTEXITCODE -ne 0) { Write-Output 'regen_golden: building gtoint_refgen failed'; exit 1 }

$exe = Join-Path $BuildDir 'gtoint_refgen.exe'
if (-not (Test-Path $exe)) { $exe = Join-Path $BuildDir 'gtoint_refgen' }
if (-not (Test-Path $exe)) { Write-Output "regen_golden: $exe not found (is libcint available? GTOINT_WITH_LIBCINT_REF=ON)"; exit 1 }

$envBin = Join-Path $Root '.mambaenv\env\Library\bin'
if (Test-Path $envBin) { $env:PATH = "$envBin;$env:PATH" }
$log = Join-Path $BuildDir 'logs\refgen.log'
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
& $exe $OutDir *> $log
$rc = $LASTEXITCODE
Get-Content $log | Select-String -Pattern 'FAIL|REFUSING|wrote|== agreement|max_abs_dev' | ForEach-Object { Write-Output $_.Line }
if ($rc -ne 0) { Write-Output "regen_golden: generator failed (exit $rc), see $log"; exit 1 }
Write-Output "regen_golden: OK -> $OutDir (log: $log)"
exit 0
