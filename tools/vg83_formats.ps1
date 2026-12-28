#requires -Version 7.3
param([Parameter(Mandatory)][string]$Slot,[Parameter(Mandatory)][string]$Session,
      [Parameter(Mandatory)][string]$OutputRoot,
      [string]$Bin='out/w4-dx/tests/Release')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$out=[IO.Path]::GetFullPath($OutputRoot)
$binPath=(Resolve-Path $Bin).Path
if (Test-Path $out) {throw 'Use a fresh output directory'}
if (Get-ChildItem Env:ISOLITH_*) {throw 'Clear inherited ISOLITH settings'}
New-Item $out -ItemType Directory | Out-Null
@{revision=(git rev-parse HEAD);binary=(Get-FileHash "$binPath/VgBench.exe").Hash} |
    ConvertTo-Json | Set-Content "$out/run.json"
& "$PSScriptRoot/isolith_slot.ps1" benchmark -Slot $Slot -Session $Session -Run {
    Push-Location $out
    try {
        $proof=$null
        foreach ($kind in '60','24','48','16','32','mixed','repeat') {
            $mixed=$kind -eq 'mixed'
            $env:ISOLITH_VERTEX_BYTES=if ($mixed) {'24'} elseif ($kind -eq 'repeat') {'60'} else {$kind}
            $env:ISOLITH_DENSITY_BATCH=if ($mixed) {'3'} else {'0'}
            $env:ISOLITH_MESH_BATCH=if ($mixed) {'7'} else {'0'}
            $env:ISOLITH_FLAT_GROUPS=$env:ISOLITH_PACK_CELLS=[int]$mixed
            & "$binPath/VgBench.exe" "$out/$kind" *> "$out/$kind.log"
            $rows=Get-Content "$out/$kind/proof.txt"
            if ($rows.Count -ne 4) {throw 'Rebuild VgBench'}
            $hash=$rows[0,1,3] -join ','
            if ($proof -and $proof -ne $hash) {throw "Geometry differs at $kind"}
            if ($mixed -and $rows[2] -ne (Get-Content "$out/24/proof.txt")[2]) {throw 'Mixed batch differs'}
            $proof=$hash
            Write-Output "$kind $hash"
        }
    } finally {
        Remove-Item Env:ISOLITH_VERTEX_BYTES,Env:ISOLITH_DENSITY_BATCH,Env:ISOLITH_MESH_BATCH,Env:ISOLITH_FLAT_GROUPS,Env:ISOLITH_PACK_CELLS -ErrorAction SilentlyContinue
        Pop-Location
    }
}
