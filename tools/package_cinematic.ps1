#requires -Version 7.3
# Run in a clean Wave 8.1 integration checkout after both Release builds.
param([Parameter(Mandatory)][string]$Destination,
      [Parameter(Mandatory)][string]$Baseline,
      [string]$Extract)
$ErrorActionPreference='Stop'
$root=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
$prior=(Resolve-Path $Baseline).Path
if(Test-Path $root){throw "Existing destination $root"}
$revision=git rev-parse HEAD
if(git status --porcelain){throw 'Use a clean validated source tree'}
$launches=[ordered]@{
    CinematicCanyon='9 Canyon 0 544 -28 0.1 30'
    MistyCanyon='4 Canyon 365 559 -570 0.105 30'
    CinematicMountain='9 MountainVirtual 92 260 -530 0.29 40'
    CinematicCaves='8 MountainCaves 465 0 -340 -0.22 12'
    CinematicSplines='3 SplineGallery 101 200 -468 0.52 165'
    NeutralModeling='1 Canyon 0 544 -28 0.1 30'
}
& "$PSScriptRoot/package_lighting.ps1" -Destination $root -Scenes "$prior/Portable/assets/scenes"
foreach($name in 'Portable','DX12'){
    $pkg="$root/$name"
    $backend=if($name -eq 'Portable'){'cuda'}else{'dx12'}
    if((Test-Path "$pkg/EditorCuda.exe") -ne ($backend -eq 'cuda')){throw 'Wrong edition'}
    if($backend -eq 'dx12' -and (Get-ChildItem "$pkg/shaders/*.ptx")){throw 'CUDA payload in DX12'}
    foreach($stem in 'MountainVirtual','SplineGallery','Canyon','MountainCaves'){
        $src="$prior/$name/assets/scenes"
        $snap=(Get-Content "$src/$stem.scene" -Raw | ConvertFrom-Json).voxelSnapshot
        if($snap.id -notmatch '^[a-f0-9]{16}$'){throw "Invalid snapshot $stem"}
        $data="$stem.layers/$($snap.id)/terrain.vta"
        if((Get-Item "$src/$data").Length -ne $snap.files.'terrain.vta'.bytes){throw $data}
        foreach($file in "$stem.scene",$data,"$stem.w6.json",'Mountain.w6f'){
            if(!(Test-Path "$src/$file")){continue}
            $target="$pkg/assets/scenes/$file"
            if(!(Test-Path $target)){
                [void][IO.Directory]::CreateDirectory((Split-Path $target))
                Copy-Item -LiteralPath "$src/$file" $target
            }
            if((Get-FileHash $target).Hash -ne (Get-FileHash "$src/$file").Hash){throw $file}
        }
    }
    Copy-Item "$prior/$name/JoltPhysics-LICENSE.txt" $pkg
    Copy-Item "$PSScriptRoot/../docs/cinematic-*.md" $pkg
    foreach($label in $launches.Keys){
        $id,$scene,$eye=$launches[$label] -split ' ',3
        $entry="Launch$label.cmd"
        @('@echo off','setlocal','cd /d "%~dp0" || exit /b 1','set ISOLITH_ADAPTIVE=1',
            "set ISOLITH_PRESET=$id",'set ISOLITH_STAGE=','set ISOLITH_VIEW=0','set ISOLITH_DIAGNOSTIC=0',
            'set ISOLITH_EV=','set ISOLITH_CAMERA_LIGHT=',
            "EditorApp.exe --scene assets/scenes/$scene.scene --initial-camera $eye %* --backend $backend",
            'exit /b %errorlevel%') | Set-Content "$pkg/$entry" -Encoding ascii
        if($name -eq 'Portable'){
            @('@echo off','setlocal','cd /d "%~dp0" || exit /b 1',('call "Portable\'+$entry+'" %*'),'exit /b %errorlevel%') |
                Set-Content "$root/$entry" -Encoding ascii
        }
    }
    python -B -c "import json,sys;sys.path.insert(0,'tools');from cine_validate import chamber;print(json.dumps(chamber(),indent=2))" |
        Set-Content "$pkg/config/shaft.json" -Encoding ascii
    if($LASTEXITCODE){throw 'Replay export failed'}
    @('@echo off','setlocal','cd /d "%~dp0" || exit /b 1','set ISOLITH_ADAPTIVE=1',
        'set "target=captures\chamber-%RANDOM%-%RANDOM%"','mkdir "%target%" || exit /b 1',
        "EditorApp.exe --backend $backend --no-splash --scene assets/scenes/MountainCaves.scene --headless-size 1280 720 --headless-camera 92 162 -275 --headless-pitch 0.08 --headless-pivot 12 --terrain-script config/shaft.json --exit-after-frame 686 --capture-dir `"%target%`"",
        'exit /b %errorlevel%') | Set-Content "$pkg/ReplaySunShaft.cmd" -Encoding ascii
    @("ISOLITH Wave 8.1 | $backend | $revision",
      'Open LaunchMistyCanyon.cmd. Window > Lighting contains artistic and quality controls.',
      'L toggles the camera light. F6 toggles camera collision. Use Save As for edits.',
      'ReplaySunShaft.cmd records a reversible MountainCaves edit inside captures.',
      'See cinematic-controls.md and cinematic-rendering.md for controls and limitations.') |
        Set-Content "$pkg/README.txt" -Encoding ascii
    $zip="$root/ISOLITH-8.1-$name.zip"
    [IO.Compression.ZipFile]::CreateFromDirectory($pkg,$zip,[IO.Compression.CompressionLevel]::Fastest,$false)
    if($Extract){
        $dest=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath("$Extract/$name")
        if(Test-Path $dest){throw "Existing extraction $dest"}
        [IO.Compression.ZipFile]::ExtractToDirectory($zip,$dest)
        foreach($file in Get-ChildItem $pkg -Recurse -File){
            $rel=[IO.Path]::GetRelativePath($pkg,$file.FullName)
            if((Get-FileHash $file).Hash -ne (Get-FileHash "$dest/$rel").Hash){throw $rel}
        }
    }
    Write-Host "Verified $zip" (Get-FileHash $zip).Hash
}
