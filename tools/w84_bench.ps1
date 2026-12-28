#requires -Version 7.3
param([Parameter(Mandatory)][string]$Slot,[Parameter(Mandatory)][string]$Session,
      [Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Side,
      [string[]]$Cases=@('Still','Flight','Turn','Return','Entrance','CaveFlight','Height','Build'),
      [string]$Profile='Integrated',[string]$Trace='time',[switch]$Shots,[hashtable]$Options=@{})
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$suiteRoot=(Resolve-Path "$PSScriptRoot/../..").Path
if ((Split-Path $suiteRoot -Leaf) -ne $Slot) {throw 'Use leased integration checkout'}
$env:TEMP=$env:TMP="$suiteRoot/tmp"
$params=@()
if ($Shots) {$params+='--shots'}
foreach($pair in $Options.GetEnumerator()) {$params+=@('--set',$pair.Key,$pair.Value)}
& "$PSScriptRoot/isolith_slot.ps1" benchmark -Slot $Slot -Session $Session -Run {
    if (Get-Process -Name cl,link,ninja -ErrorAction SilentlyContinue) {throw 'Build in progress'}
    $backend=(Resolve-Path "$PSScriptRoot/../out/dev/src/editor/EditorDx12.exe").Path
    if (Get-Process -Name EditorDx12 -ErrorAction SilentlyContinue | Where-Object Path -eq $backend) {
        throw 'This checkout already has a running editor'
    }
    python -B "$PSScriptRoot/w84_run.py" "$suiteRoot/reports/$Side" $Trace $Profile @Cases @params
}
