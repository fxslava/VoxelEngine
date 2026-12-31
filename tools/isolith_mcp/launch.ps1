#requires -Version 7.3
[CmdletBinding()]
param(
    [ValidateSet('Mountain','MCP','Bunker')][string]$Mode='Mountain',
    [ValidatePattern('^[A-Za-z0-9_-]{1,48}$')][string]$Instance,
    [switch]$EnableMcp
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path "$PSScriptRoot/../..").Path
$homeDir=Split-Path $root
$id=Split-Path $homeDir -Leaf
$runtime=Join-Path $root 'out/dev/src/editor'
$record=Get-Content -Raw -LiteralPath "$homeDir.lease.json" | ConvertFrom-Json
if (!$Instance) {$Instance=$id}
if ($record.branch -cne (git -C $root branch --show-current)) { throw 'Unexpected lease branch' }
$map=Get-Content "$runtime/inputs.json" -Raw | ConvertFrom-Json
if ($map.commit -ne (git -C $root rev-parse HEAD)) {throw 'Refresh the verified inputs with py -3.12 -B tools/isolith_dev.py'}
$document=if ($Mode -eq 'Bunker') {'UndergroundBunker'} else {'Mountain'}
$sceneKey="assets/scenes/$document.scene"
if (!(Test-Path -LiteralPath "$runtime/$sceneKey" -PathType Leaf)) {
    $source=$map.assets.$sceneKey.source
    if (!$source -or !(Test-Path -LiteralPath $source -PathType Leaf)) {
        throw "Missing $sceneKey. Fetch the branch LFS inputs and refresh tools/isolith_dev.py."
    }
}
$env:ISOLITH_MCP_INSTANCE=if ($EnableMcp -or $Mode -eq 'MCP') {$Instance} else {$null}
$env:ISOLITH_ASSET_MAP=Join-Path $runtime 'assets.tsv'
$env:LOCALAPPDATA=$env:APPDATA=$env:TEMP=$env:TMP=(New-Item -ItemType Directory -Force "$runtime/private").FullName
$env:ISOLITH_PROFILE='integrated'
$env:ISOLITH_QUALITY='0'
$env:ISOLITH_CAMERA_LIGHT='0'
$env:ISOLITH_MESH_MIB='384'
$env:ISOLITH_GEO_DIRECT='1'
$env:ISOLITH_VG_ALLOCATOR='2'
$camera=if ($Mode -eq 'Bunker') {@('-103','36.4','44','0','10')} else {@('-105.47','32.24','17','.22','3')}
Push-Location $root
try {
    & ./tools/isolith_slot.ps1 benchmark -Slot $id -Session $record.session -Run {
        Push-Location $runtime
        try {
            & ./EditorApp.exe --backend dx12 --scene "assets/scenes/$document.scene" --initial-camera @camera
            if ($LASTEXITCODE) {throw "Editor exit $LASTEXITCODE"}
        } finally {Pop-Location}
    }
} finally {Pop-Location}
