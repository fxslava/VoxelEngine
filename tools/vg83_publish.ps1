#requires -Version 7.3
param([Parameter(Mandatory)][string]$Slot,[Parameter(Mandatory)][string]$Session,
      [Parameter(Mandatory)][string]$Stage)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$prepared=(Resolve-Path -LiteralPath $Stage).Path
& "$PSScriptRoot/isolith_slot.ps1" publish -Slot $Slot -Session $Session -PublicationWave Wave8.3 -Stage $prepared -Smoke {
    param($extraction,$zipName)
    $scene=switch($zipName) {
        'ISOLITH-83-Canyon.zip' {'Canyon'}
        'ISOLITH-83-MountainCaves.zip' {'MountainCaves'}
        default {throw "Unknown edition $zipName"}
    }
    $expected=Get-Content -LiteralPath "$prepared/Reports/$scene.json" -Raw | ConvertFrom-Json -AsHashtable
    foreach ($file in $expected.Keys) {
        if ((Get-FileHash -LiteralPath "$extraction/$file").Hash -ne $expected[$file]) {throw "Invalid $file"}
    }
    if ((Get-ChildItem -LiteralPath $extraction -File -Recurse).Count -ne $expected.Count) {throw 'Unexpected file'}
    $appDataOriginal=$env:APPDATA
    $localOriginal=$env:LOCALAPPDATA
    try {
        $env:APPDATA=$env:LOCALAPPDATA="$extraction\smoke-profile"
        $process=Start-Process -FilePath $env:ComSpec -WorkingDirectory $extraction -WindowStyle Hidden -PassThru -Wait -ArgumentList @(
            '/d','/c','Evaluate.cmd','--no-splash','--headless-size','1280','720','--exit-after-frame','35',
            '--profile-dump',"$extraction\smoke.csv")
        if ($process.ExitCode) {throw "$zipName editor failed with code $($process.ExitCode)"}
        $log=Get-Content -LiteralPath "$extraction/logs/engine.log" -Raw
        foreach ($marker in 'DX12 Compute |','DX12 terrain stride 24 bytes','Frame limit reached','1280x720',
                            'DX12 editor finished with status 0',"$scene.scene",'Frame 30 |') {
            if (!$log.Contains($marker)) {throw "$zipName missing $marker"}
        }
        if ($scene -eq 'MountainCaves') {
            foreach ($marker in 'generation 288 ','Mountain.w6f','[Materials] Decoded atlas 65536 KiB') {
                if (!$log.Contains($marker)) {throw "$zipName missing $marker"}
            }
        }
        if ($log -match '\[(critical|error)\]|device removed|ok=false' -or
            !(Test-Path -LiteralPath "$extraction/smoke.csv")) {throw "Invalid editor log in $zipName"}
        Write-Host "Verified $zipName on DX12"
    } finally {
        $env:APPDATA=$appDataOriginal
        $env:LOCALAPPDATA=$localOriginal
    }
}
