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
$meta=@{revision=(git rev-parse HEAD);binary=(Get-FileHash "$binPath/VgBench.exe").Hash}
$meta | ConvertTo-Json | Set-Content "$out/run.json"
& "$PSScriptRoot/isolith_slot.ps1" benchmark -Slot $Slot -Session $Session -Run {
    Push-Location $out
    try {
        $proof=$null
        foreach ($kind in 'whole','8','2','32','1','64','4','16','flat','packed','verify') {
            $width=if ($kind -match '^\d+$') { $kind } else { '0' }
            $env:ISOLITH_DENSITY_BATCH=$env:ISOLITH_MESH_BATCH=$width
            $env:ISOLITH_FLAT_GROUPS=[int]($kind -eq 'flat')
            $env:ISOLITH_PACK_CELLS=[int]($kind -eq 'packed')
            & "$binPath/VgBench.exe" "$out/$kind" *> "$out/$kind.log"
            $hash=(Get-FileHash "$out/$kind/proof.txt").Hash
            if ($proof -and $proof -ne $hash) {throw "Different output at $kind"}
            $proof=$hash
            Write-Output "$kind $hash"
        }
    } finally {
        Remove-Item Env:ISOLITH_DENSITY_BATCH,Env:ISOLITH_MESH_BATCH,Env:ISOLITH_FLAT_GROUPS,Env:ISOLITH_PACK_CELLS -ErrorAction SilentlyContinue
        Pop-Location
    }
}
