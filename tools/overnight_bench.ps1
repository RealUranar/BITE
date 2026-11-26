<#
.SYNOPSIS
  Unattended timing run: waits for a start time, repeats the benchmark suites in rounds until a deadline,
  one JSON file per job and round. Builds nothing: pass executables that are already built.
  A/B of two builds: pass -BaseExe; its cases named by -ABFilter are run alternately with the same cases
  of -Exe (base, new, base, new) inside every round, so both see the same machine state.
.EXAMPLE
  tools\overnight_bench.ps1 -Exe build\t-bench\bench\bite_bench.exe -StartAt 21:00 -Deadline 01:25 `
      -OutDir bench\results\overnight-2026-11-26 -BaseExe <old build>\bench\gtoint_bench.exe -ABFilter b_tensor_packed
#>
param(
  [Parameter(Mandatory = $true)][string]$Exe,
  [Parameter(Mandatory = $true)][string]$OutDir,
  [string]$StartAt = '',            # HH:mm local time; '' = now
  [Parameter(Mandatory = $true)][string]$Deadline,   # HH:mm local time (next day if not after the start)
  [string]$BaseExe = '',
  [string]$ABFilter = '',
  [string]$Lock = 'D:\bench_running.lock',
  [string]$Owner = 'BITE',
  [int]$Pin = 2,
  [int]$LockGraceMinutes = 10
)
$ErrorActionPreference = 'Continue'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
function Full([string]$p) { if ([System.IO.Path]::IsPathRooted($p)) { $p } else { Join-Path $Root $p } }
$Exe = Full $Exe
$OutDir = Full $OutDir
if ($BaseExe -ne '') { $BaseExe = Full $BaseExe }
New-Item -ItemType Directory -Force $OutDir | Out-Null
$Log = Join-Path $OutDir 'driver.log'
function Say([string]$m) { $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m"; Add-Content -Path $Log -Value $line; Write-Output $line }

$now = Get-Date
$start = if ($StartAt -eq '') { $now } else { [datetime]::ParseExact($StartAt, 'HH:mm', $null) }
if ($start -lt $now.AddMinutes(-1)) { $start = $start.AddDays(1) }
$end = [datetime]::ParseExact($Deadline, 'HH:mm', $null)
while ($end -le $start) { $end = $end.AddDays(1) }
if (-not (Test-Path $Exe)) { Say "FAILED: $Exe not found"; exit 2 }
if ($BaseExe -ne '' -and -not (Test-Path $BaseExe)) { Say "FAILED: $BaseExe not found"; exit 2 }
Say "driver started; run window $($start.ToString('yyyy-MM-dd HH:mm')) .. $($end.ToString('yyyy-MM-dd HH:mm')); exe $Exe; base '$BaseExe'"

while ((Get-Date) -lt $start) { Start-Sleep -Seconds 20 }
$grace = (Get-Date).AddMinutes($LockGraceMinutes)
while ((Test-Path $Lock) -and (Get-Date) -lt $grace) { Start-Sleep -Seconds 15 }
if (Test-Path $Lock) { Say "WARNING: lock still present after $LockGraceMinutes min ($(Get-Content $Lock -TotalCount 1)); starting anyway" }
Set-Content -Path $Lock -Value "$Owner $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"

function Load-Sample([int]$n) {
  try {
    $s = Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 2 -MaxSamples $n -ErrorAction Stop
    $v = $s | ForEach-Object { $_.CounterSamples[0].CookedValue }
    return [math]::Round(($v | Measure-Object -Average).Average, 1)
  } catch { return -1 }
}
Say "total CPU load before the run (20 s average): $(Load-Sample 10) %"
$busy = Get-Process | Sort-Object CPU -Descending | Select-Object -First 6 | ForEach-Object { "$($_.ProcessName)=$([int]$_.CPU)s" }
Say "largest CPU consumers so far: $($busy -join ', ')"

# label, executable, extra arguments, first estimate of the duration in minutes
$jobs = @(
  @{ label = 'scf';        exe = $Exe; args = @('--suite', 'scf');        est = 12 }
)
if ($BaseExe -ne '' -and $ABFilter -ne '') {
  $jobs += @{ label = 'ab-base-1'; exe = $BaseExe; args = @('--suite', 'scf', '--filter', $ABFilter); est = 2 }
  $jobs += @{ label = 'ab-new-1';  exe = $Exe;     args = @('--suite', 'scf', '--filter', $ABFilter); est = 2 }
  $jobs += @{ label = 'ab-base-2'; exe = $BaseExe; args = @('--suite', 'scf', '--filter', $ABFilter); est = 2 }
  $jobs += @{ label = 'ab-new-2';  exe = $Exe;     args = @('--suite', 'scf', '--filter', $ABFilter); est = 2 }
}
$jobs += @(
  @{ label = 'all';        exe = $Exe; args = @('--suite', 'all');        est = 30 },
  @{ label = 'mt';         exe = $Exe; args = @('--suite', 'mt');         est = 20 },
  @{ label = 'contracted'; exe = $Exe; args = @('--suite', 'contracted'); est = 15 },
  @{ label = 'deriv';      exe = $Exe; args = @('--suite', 'deriv');      est = 25 }
)

$round = 0
$done = 0
while ($true) {
  $round++
  $ranAny = $false
  foreach ($j in $jobs) {
    $left = ($end - (Get-Date)).TotalMinutes
    if ($left -lt $j.est * 1.15 + 0.5) { Say "round $round $($j.label): skipped, $([math]::Round($left,1)) min left, needs about $([math]::Round($j.est,1))"; continue }
    $json = Join-Path $OutDir ("{0}-r{1:d2}.json" -f $j.label, $round)
    $out = Join-Path $OutDir ("{0}-r{1:d2}.log" -f $j.label, $round)
    $a = @($j.args) + @('--json', $json, '--pin', $Pin)
    $t0 = Get-Date
    $p = Start-Process -FilePath $j.exe -ArgumentList $a -WorkingDirectory $Root -NoNewWindow -PassThru `
           -RedirectStandardOutput $out -RedirectStandardError "$out.err"
    $null = $p.Handle
    $msLeft = [int][math]::Max(1000, ($end - (Get-Date)).TotalMilliseconds)
    if (-not $p.WaitForExit($msLeft)) {
      try { $p.Kill() } catch { }
      Remove-Item $json -ErrorAction SilentlyContinue
      Say "round $round $($j.label): KILLED at the deadline (partial result removed)"
      break
    }
    $min = ((Get-Date) - $t0).TotalMinutes
    $j.est = $min
    $ranAny = $true
    $done++
    Say ("round {0} {1}: exit {2}, {3:n1} min, load after {4} %" -f $round, $j.label, $p.ExitCode, $min, (Load-Sample 3))
  }
  if (-not $ranAny) { break }
}
Remove-Item $Lock -ErrorAction SilentlyContinue
Say "finished: $done jobs in $($round - 1) complete or partial rounds; lock released"
Set-Content -Path (Join-Path $OutDir 'DONE') -Value (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
exit 0
