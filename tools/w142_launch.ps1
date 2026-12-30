#requires -Version 7.3
[CmdletBinding()]
param(
    [ValidateSet('Mountain','MountainSimple','MountainFull','MountainGrass','MountainCombined','MountainCaves')]
    [string]$Variant='Mountain',
    [switch]$CreateLaunchers,
    [switch]$Verify
)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
$slotRoot=Split-Path $root
$id=Split-Path $slotRoot -Leaf
$metadata=Get-Content "$slotRoot.lease.json" -Raw | ConvertFrom-Json
$runtime=Join-Path $root 'out/dev/src/editor'
$bin=Join-Path $runtime 'EditorDx12.exe'
Push-Location $root
try {
    $revision=git rev-parse HEAD
    if((Split-Path $root -Leaf) -ne 'integration' -or
       (git branch --show-current) -ne $metadata.branch -or
       $revision -ne (Get-Content "$runtime/inputs.json" -Raw | ConvertFrom-Json).commit) {
        throw 'Refresh the private inputs and build from the integration worktree.'
    }
    $receipt=Get-Content "$slotRoot/reports/release.json" -Raw | ConvertFrom-Json
    if($revision -ne $receipt.commit -or (Get-FileHash -LiteralPath $bin).Hash -ne $receipt.sha256) {
        throw 'The verified Wave 14.2 build and this checkout differ.'
    }
    if($CreateLaunchers) {
        foreach($sample in 'Mountain','MountainSimple','MountainFull','MountainGrass','MountainCombined','MountainCaves') {
            $lines=@('@echo off','setlocal','cd /d "%~dp0integration" || exit /b 1',
                ('pwsh -NoLogo -NoProfile -File "%~dp0integration\tools\w142_launch.ps1" -Variant '+$sample),
                'if errorlevel 1 pause')
            $target=Join-Path $slotRoot "Launch$sample.cmd"
            if(Test-Path -LiteralPath $target) {
                if(Compare-Object (Get-Content -LiteralPath $target) $lines -SyncWindow 0) {
                    throw "A different launcher exists at $target"
                }
            } else {
                $lines | Set-Content -LiteralPath $target -Encoding ascii
            }
        }
        return
    }

    $sampleScene=if($Variant -eq 'MountainCaves'){'MountainCaves'}else{'Mountain'}
    $applicationDirectory=Join-Path $runtime 'private/w142'
    if($Verify) {
        $applicationDirectory=Join-Path $slotRoot "reports/launch/$Variant"
        if(Test-Path -LiteralPath $applicationDirectory) {throw 'A verification receipt already exists.'}
    }
    [void][IO.Directory]::CreateDirectory($applicationDirectory)
    $arguments=@('--no-splash','--scene',"assets/scenes/$sampleScene.scene")
    $pose=switch($Variant) {
        MountainCaves {468;32;-349;0.8;30}
        MountainGrass {-105.47;32.24;17;0.22;3}
        MountainCombined {-105.47;32.24;17;0.22;3}
        default {0;69.94;-30;0.30;6}
    }
    if($Verify) {
        $arguments+=@('--exit-after-frame',85,'--headless-size',1280,720,'--headless-camera')+$pose[0..2]+
                    @('--headless-pitch',$pose[3],'--headless-pivot',$pose[4],'--capture-dir',$applicationDirectory)
    } elseif($Variant -in 'MountainGrass','MountainCombined','MountainCaves') {
        $arguments+=@('--initial-camera')+$pose
    }
    $vars=@{
        LOCALAPPDATA=$applicationDirectory; APPDATA=$applicationDirectory; TEMP=$applicationDirectory; TMP=$applicationDirectory
        ISOLITH_ASSET_MAP="$runtime/assets.tsv"; ISOLITH_PROFILE='integrated'; ISOLITH_DRED='1'
        ISOLITH_CAMERA_LIGHT='1'; ISOLITH_GEO_DIRECT='1'; ISOLITH_MESH_MIB='512'; ISOLITH_VG_ALLOCATOR='2'
        ISOLITH_GEO_MATCH=$(if($Variant -eq 'MountainCombined'){'combined'}else{'geology'})
    }
    if($Variant -ne 'Mountain') {
        $vars.ISOLITH_GEO_EVAL=if($Variant -eq 'MountainSimple'){'1'}else{'0'}
    }
    if($Verify) {$vars.ISOLITH_GRASS_TRACE="$applicationDirectory/grass.csv"}
    & "$PSScriptRoot/isolith_slot.ps1" benchmark -Slot $id -Session $metadata.session -Run {
        Push-Location $runtime
        $saved=@{}
        try {
            # Interactive evaluation must not inherit a prior diagnostic replay,
            # capture request or a diagnostic grass mode from the parent shell.
            foreach($key in [Environment]::GetEnvironmentVariables().Keys) {
                if($key -like 'ISOLITH_*' -and !$vars.ContainsKey($key)) {
                    $saved[$key]=[Environment]::GetEnvironmentVariable($key)
                    [Environment]::SetEnvironmentVariable($key,$null)
                }
            }
            foreach($key in $vars.Keys) {
                $saved[$key]=[Environment]::GetEnvironmentVariable($key)
                [Environment]::SetEnvironmentVariable($key,$vars[$key])
            }
            Write-Host "ISOLITH 14.2  $revision  $Variant  DX12 Release"
            $run=Join-Path $slotRoot ('reports/launch-'+(Get-Date -Format 'yyyyMMdd-HHmmssfff'))
            [void][IO.Directory]::CreateDirectory($run)
            @{commit=$revision;sha256=$receipt.sha256;executable=$bin;variant=$Variant;options=$arguments;settings=$vars} |
                ConvertTo-Json -Depth 4 | Set-Content "$run/run.json"
            & $bin @arguments | Out-Null
            $status=$LASTEXITCODE
            foreach($name in 'engine.log','dx12-session.log','dx12-errors.log') {
                if(Test-Path -LiteralPath "logs/$name"){Copy-Item -LiteralPath "logs/$name" -Destination $run}
            }
            if($status -or (Select-String -Quiet '\[error\]|\[critical\]|Device removed' "$run/engine.log")) {
                throw "Inspect $run (exit $status)."
            }
            if($Verify) {
                Copy-Item "$run/engine.log" "$applicationDirectory/engine.log"
                if(!(Test-Path "$applicationDirectory/frame-85.png") -or
                   !(Select-String -Quiet 'Frame limit reached' "$run/engine.log")) {throw 'Capture failed'}
                $shaded=Select-String -Quiet '\[Grass\] chunks=.*source=VVM' "$run/engine.log"
                if($shaded -ne ($Variant -notin 'MountainSimple','Mountain')) {throw 'Unexpected distribution source'}
            }
        } finally {
            foreach($key in $saved.Keys){[Environment]::SetEnvironmentVariable($key,$saved[$key])}
            Pop-Location
        }
    }
} finally {Pop-Location}

