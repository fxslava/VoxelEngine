#requires -Version 7.3
param([string[]]$Cases,[ValidateSet('Mountain','Baker','Flight')][string]$Launch,[switch]$Prepare)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
Set-Location (Split-Path $PSScriptRoot)
$base=(Resolve-Path ..).Path
$lease=Get-Content "$base.lease.json" -Raw | ConvertFrom-Json
if((git branch --show-current) -ne $lease.branch -or $lease.owner -ne $env:USERNAME){throw 'Mismatched lease'}
$identity=@{Slot=(Split-Path $base -Leaf);Session=$lease.session}
$env:TMP=$env:TEMP="$base/tmp"
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH="$base/py;$base/../S07/py;$PWD/tools"
$views=@{Mountain='production-auto';Baker='inspect-auto';Flight='return-auto'}
if($Prepare) {
    $shell=(Get-Process -Id $PID).Path
    foreach($label in $views.Keys){
        $lines=@('@echo off','setlocal','cd /d "%~dp0integration"',
            ('"'+$shell+'" -NoLogo -NoProfile -File tools\w153.ps1 -Launch '+$label),'if errorlevel 1 pause')
        Set-Content "$base/Launch$label.cmd" -Value $lines -Encoding ascii
    }
}
if($Launch){$Cases=@('manual:'+$views[$Launch])}
if($Cases){
    & "$base/isolith_slot.ps1" benchmark @identity -Run {
        python -B tools/w153_run.py @Cases
    }
}
