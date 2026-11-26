<#
.SYNOPSIS
  Single entry point to configure / build / test gtoint (Windows, clang-cl + VS environment).
  All raw output goes to <builddir>\logs\*.log; stdout carries only a compact summary.
.EXAMPLE
  tools\build.ps1 -Preset win-clang-release -Test
  tools\build.ps1 -Preset win-clang-debug -BuildDir D:\x\mybuild -Target gtoint_tests_unit -Test -Label unit
#>
param(
  [string]$Preset = 'win-clang-release',
  [string]$BuildDir = '',
  [string]$Target = '',
  [switch]$Test,
  [string]$Label = '',
  [string]$Filter = '',
  [switch]$Clean,
  # extra configure arguments, e.g. -CMakeArgs '-DGTOINT_OPENMP=OFF -DGTOINT_BLAS=NONE'
  [string]$CMakeArgs = ''
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if ($BuildDir -eq '') { $BuildDir = Join-Path $Root "build\$Preset" }
$BuildDir = [System.IO.Path]::GetFullPath($BuildDir)
$LogDir = Join-Path $BuildDir 'logs'

if ($Clean -and (Test-Path $BuildDir)) { Remove-Item -Recurse -Force $BuildDir }
New-Item -ItemType Directory -Force $LogDir | Out-Null

# ---- VS x64 environment ----------------------------------------------------
if (-not $env:VSCMD_VER -and -not $env:VCINSTALLDIR) {
  # newest installed Visual Studio with the C++ tools (2022 on the first machine, 18 on the second)
  $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
  $vsRoot = if (Test-Path $vswhere) { & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath } else { 'C:\Program Files\Microsoft Visual Studio\2022\Community' }
  $vcvars = "$vsRoot\VC\Auxiliary\Build\vcvars64.bat"
  if (-not (Test-Path $vcvars)) { Write-Output "FAILED: vcvars64.bat not found: $vcvars"; exit 2 }
  # VSCMD_SKIP_SENDTELEMETRY: otherwise vcvars spawns vctip.exe, which can keep our pipes open and hang the caller
$dump = cmd.exe /d /c "set VSCMD_SKIP_SENDTELEMETRY=1&& `"$vcvars`" >nul 2>&1 && set"
  foreach ($line in $dump) {
    $i = $line.IndexOf('=')
    if ($i -gt 0) { Set-Item -Path ("env:" + $line.Substring(0, $i)) -Value $line.Substring($i + 1) }
  }
}
# env prefix first (ninja, libiomp5md.dll, MKL); the llvm prefix is deliberately NOT on the
# run-time PATH (its libomp.dll must never be picked up). Compilers are pinned by the presets.
$envBin = Join-Path $Root '.mambaenv\env\Library\bin'
$env:PATH = "$envBin;$(Join-Path $Root '.mambaenv\env');$env:PATH"
$cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $cmake) { $cmake = 'C:\Strawberry\c\bin\cmake.exe' }
$ctest = Join-Path (Split-Path $cmake) 'ctest.exe'

function Invoke-Step([string]$Name, [string]$Exe, [string]$ArgString, [string]$Log) {
  $err = "$Log.err"
  # Wait for the process itself only. Start-Process -Wait also waits for every descendant, and vctip.exe
  # (Visual Studio telemetry, started by the MSVC tools) can outlive a build or test run by minutes.
  $p = Start-Process -FilePath $Exe -ArgumentList $ArgString -WorkingDirectory $Root -NoNewWindow -PassThru `
        -RedirectStandardOutput $Log -RedirectStandardError $err
  $null = $p.Handle   # keeps ExitCode available after the process has exited
  $p.WaitForExit()
  # A surviving vctip.exe may still hold the log files open: merging stderr into the log is best effort.
  try {
    if (Test-Path $err) { Get-Content $err | Add-Content $Log -ErrorAction Stop; Remove-Item $err -ErrorAction Stop }
  } catch { }
  return $p.ExitCode
}
function Show-Errors([string]$Name, [string]$Log) {
  Write-Output "FAILED: $Name (see $Log)"
  $files = @($Log, "$Log.err") | Where-Object { Test-Path $_ }
  Select-String -Path $files -Pattern '\berror\b|FAILED' | Select-Object -First 20 | ForEach-Object { Write-Output $_.Line.Trim() }
}

# ---- configure ---------------------------------------------------------------
$log = Join-Path $LogDir 'configure.log'
$rc = Invoke-Step 'configure' $cmake "--preset $Preset -B `"$BuildDir`" $CMakeArgs" $log
if ($rc -ne 0) { Show-Errors 'configure' $log; exit 1 }
Write-Output "configure OK [$Preset] -> $BuildDir"

# ---- build -----------------------------------------------------------------
$log = Join-Path $LogDir 'build.log'
$a = "--build `"$BuildDir`""
if ($Target -ne '') { $a += " --target $Target" }
$rc = Invoke-Step 'build' $cmake $a $log
if ($rc -ne 0) { Show-Errors 'build' $log; exit 1 }
$warn = (Select-String -Path $log -Pattern '\bwarning\b' -AllMatches | Measure-Object).Count
Write-Output "build OK ($warn warning lines; log: $log)"

# ---- test ------------------------------------------------------------------
if ($Test) {
  $log = Join-Path $LogDir 'ctest.log'
  $a = "--test-dir `"$BuildDir`" --output-on-failure --no-tests=error"
  if ($Label -ne '')  { $a += " -L `"$Label`"" }
  if ($Filter -ne '') { $a += " -R `"$Filter`"" }
  $rc = Invoke-Step 'ctest' $ctest $a $log
  $lines = Get-Content $log
  $tot = $lines | Where-Object { $_ -match 'tests passed' } | Select-Object -First 1
  if ($tot) { Write-Output "tests: $($tot.Trim()) (log: $log)" } else { Write-Output "tests: no summary (log: $log)" }
  if ($rc -ne 0) {
    $failed = @()
    $inFail = $false
    foreach ($l in $lines) {
      if ($l -match 'The following tests FAILED') { $inFail = $true; continue }
      if ($inFail -and $l -match '^\s*\d+ - (\S+)') { $failed += $Matches[1] }
    }
    if ($failed.Count -gt 0) { Write-Output ("FAILED tests: " + ($failed -join ', ')) }
    foreach ($name in $failed) {
      Write-Output "--- $name ---"
      $out = @(); $cap = $false
      foreach ($l in $lines) {
        if ($l -match '^\s*\d+/\d+ Test\s+#\d+: (\S+)') { $cap = ($Matches[1] -eq $name); continue }
        if ($cap) { $out += $l }
      }
      $out | Select-Object -First 30 | ForEach-Object { Write-Output $_ }
    }
    exit 1
  }
}
exit 0
