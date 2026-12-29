[CmdletBinding()]
param([ValidateRange(0,6)][int]$Choice=0)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
Set-Location (Resolve-Path "$PSScriptRoot/../..")
$leaseRoot=(Resolve-Path ..).Path
$slot=Split-Path $leaseRoot -Leaf
$branch=git branch --show-current
$tool="$HOME/.codex/skills/isolith-workspace/scripts/isolith_slot.ps1"
$lease=& $tool status | Where-Object { $_.slot -eq $slot -and $_.branch -eq $branch -and $_.owner -ceq $env:USERNAME }
if(!$lease -or $lease.state -notin 'active','held'){throw 'Launch from the held integration checkout'}
if($env:CODEX_THREAD_ID -and $env:CODEX_THREAD_ID -ne $lease.session){throw 'Different Codex session owns this lease'}
$env:TEMP=$env:TMP="$leaseRoot/tmp"
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONPATH="$pwd/tools;$PSScriptRoot"
$runner="$PSScriptRoot/demo.py"
$outputRoot="$leaseRoot/reports/rtx5070"
& $tool benchmark -Slot $slot -Session $lease.session -Run {
    $PSNativeCommandUseErrorActionPreference=$true
    python -B -u $runner $outputRoot $Choice
}
