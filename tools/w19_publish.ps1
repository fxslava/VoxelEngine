#requires -Version 7.3
param([Parameter(Mandatory)][string]$Slot,[Parameter(Mandatory)][string]$Session,
      [Parameter(Mandatory)][string]$Stage)
$ErrorActionPreference='Stop'
# The slot publisher extracts each archive under the leased root, holds the
# shared adapter through the launches and advances latest.json only on success.
$testPackage={
    param($extraction,$zipName)
    $info=Get-Content -Raw -LiteralPath "$extraction/config/distribution.json" | ConvertFrom-Json -AsHashtable
    if($info.configuration -ne 'Release' -or $info.cuda -ne 'OFF'){throw 'Expected Native DX12 Release'}
    foreach($path in $info.sha256.Keys){
        if((Get-FileHash -LiteralPath "$extraction/$path").Hash -ne $info.sha256[$path]){throw "Digest mismatch for $path"}
    }
    $checks=@()
    $cases=if($zipName -like '*TestTrack*'){@('VehiclePhysics')}else{@('MountainVehicle','MountainCavesVehicle','VehicleDiagnostics','VehiclePhysics')}
    foreach($case in $cases){
        $env:ISOLITH_DRIVE_TRACE="$extraction/$case.csv"
        $env:ISOLITH_DRIVE_ROUTE=if($case -eq 'MountainCavesVehicle'){'cave'}else{'fast'}
        $output=Join-Path $extraction "smoke-$case.log"
        & "$extraction/Launch$case.cmd" --no-splash --headless-size 960 540 --exit-after-frame 190 *> $output
        $code=$LASTEXITCODE
        $log=Get-Content -Raw -LiteralPath "$extraction/logs/engine.log"
        if($code -or $log -notmatch 'Frame limit reached' -or $log -match '\[(critical|error)\]' -or
           $log -notmatch 'DX12 Compute'){throw "Launch failed $case, see $extraction/logs/engine.log"}
        Copy-Item -LiteralPath "$extraction/logs/engine.log" -Destination "$extraction/engine-$case.log"
        $rows=Import-Csv -LiteralPath $env:ISOLITH_DRIVE_TRACE
        $last=$rows[-1]
        if($rows.Count -ne 190){throw "Incomplete launch $case"}
        if($case -ne 'VehicleDiagnostics'){
            if([int]$last.tick -lt 240 -or [int]$last.possessed -ne 1 -or [double]$last.speed -lt 1 -or
               !($rows | Where-Object {[int]$_.contacts -ge 2})){throw "No drive or contact for $case"}
            if($case -ne 'VehiclePhysics' -and [int]$last.resident -lt 1){throw "Missing terrain collision $case"}
        } elseif([int]$last.tick -ne 0){throw 'Diagnostics launcher should start in Edit'}
        $checks+=@{launcher=$case;frames=$rows.Count;ticks=[int]$last.tick;speed=[double]$last.speed;pages=[int]$last.resident}
    }
    [pscustomobject]@{package=$zipName;build=@{commit=$info.revision};cases=$checks}
}
$trace=$env:ISOLITH_DRIVE_TRACE
$route=$env:ISOLITH_DRIVE_ROUTE
try {
    & "$PSScriptRoot/isolith_slot.ps1" publish -PublicationWave Wave19 -Slot $Slot -Session $Session -Stage $Stage -Smoke $testPackage
} finally {
    $env:ISOLITH_DRIVE_TRACE=$trace
    $env:ISOLITH_DRIVE_ROUTE=$route
}

