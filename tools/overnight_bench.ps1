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
  # second A/B: -BaseExe2 (another older build) against -Exe for the cases named by -ABFilter2
  # (labels ab2-base-*, ab2-new-*)
  [string]$BaseExe2 = '',
  [string]$ABFilter2 = '',
  [string]$ABSuite2 = 'scf',
  [string]$Only = '',               # comma-separated job labels to run (scf,ab,ab2,all,mt,contracted,deriv); '' = all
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
if ($BaseExe2 -ne '') { $BaseExe2 = Full $BaseExe2; if (-not (Test-Path $BaseExe2)) { Write-Output "FAILED: $BaseExe2 not found"; exit 2 } }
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
# The lock file cannot be deleted (drive root): a first word RELEASED means free, HELD means taken.
function Lock-Held { (Test-Path $Lock) -and -not ((Get-Content $Lock -TotalCount 1) -match '^RELEASED') }
while ((Lock-Held) -and (Get-Date) -lt $grace) { Start-Sleep -Seconds 15 }
if (Lock-Held) { Say "WARNING: lock still held after $LockGraceMinutes min ($(Get-Content $Lock -TotalCount 1)); starting anyway" }
Set-Content -Path $Lock -Value "HELD by $Owner $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') - timing run until $($end.ToString('yyyy-MM-dd HH:mm'))"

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

# A job is a list of steps (label, executable, arguments) run one after another, all or nothing per round,
# with a first estimate of its duration in minutes (replaced by the measured duration after its first run).
function Step([string]$label, [string]$exe, [string[]]$a) { return @{ label = $label; exe = $exe; args = $a } }
$jobs = @(
  @{ label = 'scf'; est = 12; steps = @((Step 'scf' $Exe @('--suite', 'scf'))) }
)
if ($BaseExe -ne '' -and $ABFilter -ne '') {
  $f = @('--suite', 'scf', '--filter', $ABFilter)
  $jobs += @{ label = 'ab'; est = 3; steps = @((Step 'ab-base-1' $BaseExe $f), (Step 'ab-new-1' $Exe $f),
                                              (Step 'ab-base-2' $BaseExe $f), (Step 'ab-new-2' $Exe $f)) }
}
if ($BaseExe2 -ne '' -and $ABFilter2 -ne '') {
  $f2 = @('--suite', $ABSuite2, '--filter', $ABFilter2)
  $jobs += @{ label = 'ab2'; est = 3; steps = @((Step 'ab2-base-1' $BaseExe2 $f2), (Step 'ab2-new-1' $Exe $f2),
                                               (Step 'ab2-base-2' $BaseExe2 $f2), (Step 'ab2-new-2' $Exe $f2)) }
}
$jobs += @(
  @{ label = 'all';        est = 30; steps = @((Step 'all' $Exe @('--suite', 'all'))) },
  @{ label = 'mt';         est = 20; steps = @((Step 'mt' $Exe @('--suite', 'mt'))) },
  @{ label = 'contracted'; est = 15; steps = @((Step 'contracted' $Exe @('--suite', 'contracted'))) },
  @{ label = 'deriv';      est = 25; steps = @((Step 'deriv' $Exe @('--suite', 'deriv'))) }
)
if ($Only -ne '') { $jobs = @($jobs | Where-Object { ($Only -split ',') -contains $_.label }) }

$round = 0
$done = 0
$killed = $false
while (-not $killed) {
  $round++
  $ranAny = $false
  foreach ($j in $jobs) {
    $left = ($end - (Get-Date)).TotalMinutes
    if ($left -lt $j.est * 1.15 + 0.5) { Say "round $round $($j.label): skipped, $([math]::Round($left,1)) min left, needs about $([math]::Round($j.est,1))"; continue }
    $t0 = Get-Date
    $codes = @()
    foreach ($s in $j.steps) {
      $json = Join-Path $OutDir ("{0}-r{1:d2}.json" -f $s.label, $round)
      $out = Join-Path $OutDir ("{0}-r{1:d2}.log" -f $s.label, $round)
      $a = @($s.args) + @('--json', $json, '--pin', $Pin)
      $p = Start-Process -FilePath $s.exe -ArgumentList $a -WorkingDirectory $Root -NoNewWindow -PassThru `
             -RedirectStandardOutput $out -RedirectStandardError "$out.err"
      $null = $p.Handle
      $msLeft = [int][math]::Max(1000, ($end - (Get-Date)).TotalMilliseconds)
      if (-not $p.WaitForExit($msLeft)) {
        try { $p.Kill() } catch { }
        Remove-Item $json -ErrorAction SilentlyContinue
        Say "round $round $($s.label): KILLED at the deadline (partial result removed)"
        $killed = $true
        break
      }
      $codes += $p.ExitCode
    }
    if ($killed) { break }
    $min = ((Get-Date) - $t0).TotalMinutes
    $j.est = $min
    $ranAny = $true
    $done++
    Say ("round {0} {1}: exit {2}, {3:n1} min, load after {4} %" -f $round, $j.label, ($codes -join '/'), $min, (Load-Sample 3))
  }
  if (-not $ranAny) { break }
}
Set-Content -Path $Lock -Value "RELEASED by $Owner $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') - timing run ended"
Say "finished: $done jobs in $($round - 1) complete or partial rounds; lock released"
Set-Content -Path (Join-Path $OutDir 'DONE') -Value (Get-Date -Format 'yyyy-MM-dd HH:mm:ss')
exit 0
