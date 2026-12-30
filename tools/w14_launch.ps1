#requires -Version 7.3
param(
    [Parameter(Mandatory)][ValidateSet('Mountain','MountainCaves')][string]$Demo,
    [switch]$Verify
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$homeSlot = Split-Path $root
$id = Split-Path $homeSlot -Leaf
$metadata = Get-Content "$homeSlot.lease.json" -Raw | ConvertFrom-Json
$runtime = Join-Path $root 'out/dev/src/editor'
$folder = Join-Path $homeSlot "reports/production/$Demo"
$scene = Join-Path $folder "$Demo.scene"
if (!(Test-Path -LiteralPath $scene)) {throw "Missing demo snapshot $scene"}
$target = (Get-Content "$folder/centres.json" -Raw | ConvertFrom-Json).target
$pose = @($target[0], ($target[1]+13), ($target[2]-14), .76, 18)
$options = @('--no-splash', '--scene', $scene, '--initial-camera') + $pose
if ($Verify) {
    $proof = Join-Path $folder 'preview'
    [void][IO.Directory]::CreateDirectory($proof)
    $command = @{op='geometryTest'; step='probe'; label='smoke'; atFrame=15; directory=$folder}
    ConvertTo-Json -InputObject @($command) | Set-Content "$proof/actions.json"
    $options += @('--headless-size', 960, 600, '--terrain-script', "$proof/actions.json",
                  '--capture-dir', $proof, '--exit-after-frame', 65)
}
Push-Location $root
try {
    if ((git branch --show-current) -ne $metadata.branch -or
        (git rev-parse HEAD) -ne (Get-Content "$runtime/inputs.json" -Raw | ConvertFrom-Json).commit) {
        throw 'Refresh the verified asset map and build this checkout before launch.'
    }
    & "$PSScriptRoot/isolith_slot.ps1" benchmark -Slot $id -Session $metadata.session -Run {
        Push-Location $runtime
        try {
            $privateDir = Join-Path $runtime "private/$Demo"
            [void][IO.Directory]::CreateDirectory($privateDir)
            $env:LOCALAPPDATA = $env:APPDATA = $env:TMP = $env:TEMP = $privateDir
            $env:ISOLITH_ASSET_MAP = "$runtime/assets.tsv"
            $env:ISOLITH_PROFILE = 'integrated'
            $env:ISOLITH_GEO_DIRECT = '1'
            $env:ISOLITH_CAMERA_LIGHT = '1'
            $env:ISOLITH_MESH_MIB = '512'
            $env:ISOLITH_VG_ALLOCATOR = '2'
            & "$runtime/EditorDx12.exe" @options | Out-Null
            if ($LASTEXITCODE) {throw "Editor exit code $LASTEXITCODE"}
            if ($Verify) {
                Copy-Item logs/engine.log "$proof/engine.log"
                if (!(Select-String -Quiet 'Frame limit reached' "$proof/engine.log") -or
                    !(Test-Path "$proof/frame-65.png.ui.png") -or
                    (Get-FileHash "$folder/smoke.obj").Hash -ne (Get-FileHash "$folder/after.obj").Hash) {
                    throw 'Demo replay or capture failed.'
                }
            }
        } finally {Pop-Location}
    }
} finally {Pop-Location}
