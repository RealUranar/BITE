# Runs the three configurations and the excerpt check one after another; writes a short summary file.
# Usage: powershell -ExecutionPolicy Bypass -File tools\verify3.ps1 [-Out build\verify3.txt]
param([string]$Out = "build\verify3.txt")
$root = Split-Path $PSScriptRoot -Parent
Set-Location $root
$cfg = @(
  @{ dir = "build\v-default"; args = "" },
  @{ dir = "build\v-shared";  args = "-DBITE_BUILD_SHARED=ON" },
  @{ dir = "build\v-noomp";   args = "-DBITE_OPENMP=OFF -DBITE_BLAS=NONE" })
"verify3 started $(Get-Date -Format 'yyyy-MM-dd HH:mm') at $(git rev-parse --short HEAD) + working tree" | Set-Content $Out
foreach ($c in $cfg) {
  $a = @("-ExecutionPolicy", "Bypass", "-File", "tools\build.ps1", "-BuildDir", $c.dir, "-Test")
  if ($c.args) { $a += @("-CMakeArgs", $c.args) }
  $log = & powershell @a 2>&1 | Out-String
  "--- $($c.dir) (exit $LASTEXITCODE)" | Add-Content $Out
  ($log -split "`r?`n" | Select-String -Pattern "tests passed|tests failed|warning lines|\*\*\*Failed|\(Failed\)|Timeout|error" | Select-Object -First 30 | ForEach-Object { $_.Line.Trim() }) | Add-Content $Out
}
"--- excerpts" | Add-Content $Out
(& py -3.12 tools\report\check_excerpts.py docs\implementation.md docs\pitfalls.md 2>&1 | Select-Object -Last 3) | Add-Content $Out
"verify3 finished $(Get-Date -Format 'yyyy-MM-dd HH:mm')" | Add-Content $Out
