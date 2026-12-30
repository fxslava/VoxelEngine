#requires -Version 7.3
param([ValidateSet('Mountain','MountainCaves','Canyon')][string]$Scene='Mountain',
      [ValidateSet('geology','source','palette','spatial','combined')][string]$Color='geology',
      [switch]$Verify)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
$slotRoot=Split-Path $root
$id=Split-Path $slotRoot -Leaf
$metadata=Get-Content "$slotRoot.lease.json" -Raw | ConvertFrom-Json
$runtime=Join-Path $root 'out/dev/src/editor'
Push-Location $root
try {
    if((git branch --show-current) -ne $metadata.branch -or
       (git rev-parse HEAD) -ne (Get-Content "$runtime/inputs.json" -Raw | ConvertFrom-Json).commit) {
        throw 'Refresh the private asset map and build this checkout before launch.'
    }
    & "$PSScriptRoot/isolith_slot.ps1" benchmark -Slot $id -Session $metadata.session -Run {
        Push-Location $runtime
        try {
            $privateDir=Join-Path $runtime "private/w141-$Scene"
            if($Verify) {$privateDir=Join-Path $slotRoot "reports/smoke/$Scene-$Color"}
            [void][IO.Directory]::CreateDirectory($privateDir)
            $env:LOCALAPPDATA=$env:APPDATA=$env:TMP=$env:TEMP=$privateDir
            $env:ISOLITH_ASSET_MAP="$runtime/assets.tsv"
            $env:ISOLITH_PROFILE='integrated'
            $env:ISOLITH_DRED='1'
            $env:ISOLITH_GEO_DIRECT='1'
            $env:ISOLITH_GEO_EVAL='0'
            $env:ISOLITH_GEO_MATCH=$Color
            $env:ISOLITH_CAMERA_LIGHT='1'
            $env:ISOLITH_MESH_MIB='512'
            $env:ISOLITH_VG_ALLOCATOR='2'
            $options=@('--no-splash','--scene',"assets/scenes/$Scene.scene")
            if($Scene -eq 'MountainCaves') {$options+=@('--initial-camera',468,32,-349,.8,30)}
            if($Verify) {
                $env:ISOLITH_GRASS_TRACE="$privateDir/grass.csv"
                $options+=@('--capture-dir',$privateDir,'--exit-after-frame',75,'--headless-size',1024,576)
            }
            & "$runtime/EditorDx12.exe" @options | Out-Null
            if($LASTEXITCODE) {throw "Editor exit code $LASTEXITCODE"}
            if($Verify) {
                Copy-Item logs/engine.log "$privateDir/engine.log"
                if(!(Select-String -Quiet 'Frame limit reached' "$privateDir/engine.log") -or
                   !(Test-Path "$privateDir/frame-75.png.ui.png") -or
                   (Select-String -Quiet '\[error\]|\[critical\]|Device removed' "$privateDir/engine.log")) {
                    throw 'Editor smoke failed'
                }
                if($Scene -ne 'Canyon' -and !(Select-String -Quiet '\[Grass\] chunks=' "$privateDir/engine.log")) {
                    throw 'Grass did not start'
                }
            }
        } finally {Pop-Location}
    }
} finally {Pop-Location}
