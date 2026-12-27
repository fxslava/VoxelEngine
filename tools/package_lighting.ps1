#requires -Version 7.3
param([Parameter(Mandatory)][string]$Destination,[Parameter(Mandatory)][string]$Scenes,
      [switch]$Archive)
$ErrorActionPreference='Stop'
$root=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if(Test-Path $root){throw "Existing destination $root"}
& "$PSScriptRoot/package_wave4.ps1" -Destination $root
foreach($name in 'Portable','DX12'){
    $pkg="$root/$name"
    $backend=if($name -eq 'Portable'){'cuda'}else{'dx12'}
    $receipt=Get-Content "$pkg/config/wave4.json" -Raw | ConvertFrom-Json -AsHashtable
    $receipt.wave=8
    foreach($stem in 'Canyon','MountainCaves'){
        $scene="$Scenes/$stem.scene"
        $snapshot=(Get-Content $scene -Raw | ConvertFrom-Json).voxelSnapshot
        if($snapshot.id -notmatch '^[a-f0-9]{16}$'){throw "Invalid snapshot $stem"}
        $data="$stem.layers/$($snapshot.id)/terrain.vta"
        if((Get-Item "$Scenes/$data").Length -ne $snapshot.files.'terrain.vta'.bytes){throw "Invalid data $data"}
        foreach($file in "$stem.scene",$data,"$stem.w6.json","$stem.w6f",'Mountain.w6f'){
            if(!(Test-Path -LiteralPath "$Scenes/$file")){continue}
            $target="$pkg/assets/scenes/$file"
            [void][IO.Directory]::CreateDirectory((Split-Path $target))
            Copy-Item -LiteralPath "$Scenes/$file" $target
            $hash=(Get-FileHash $target).Hash
            if($hash -ne (Get-FileHash "$Scenes/$file").Hash){throw "Copy failed $file"}
            $receipt.sha256["assets/scenes/$file"]=$hash
        }
        $title,$eye=if($stem -eq 'Canyon'){'Canyon','0 544 -28 0.55 30'}else{'Caves','465 0 -340 -0.22 12'}
        $entry="LaunchLighting$title.cmd"
        @('@echo off','cd /d "%~dp0" || exit /b 1','setlocal','set ISOLITH_ADAPTIVE=1',
            "EditorApp.exe --scene assets/scenes/$stem.scene --initial-camera $eye %* --backend $backend",
            'exit /b %errorlevel%') | Set-Content "$pkg/$entry" -Encoding ascii
        $receipt.sha256[$entry]=(Get-FileHash "$pkg/$entry").Hash
        if($name -eq 'Portable'){
            @('@echo off','cd /d "%~dp0" || exit /b 1',('call "Portable\'+$entry+'" %*'),'exit /b %errorlevel%') |
                Set-Content "$root/$entry" -Encoding ascii
        }
    }
    Copy-Item "$PSScriptRoot/../docs/wave8-lighting-guide.md" "$pkg/Lighting.md"
    python -B -c "import json,sys;sys.path.insert(0,'tools');from lighting_replay import chamber;print(json.dumps(chamber(),indent=2))" |
        Set-Content "$pkg/config/chamber.json" -Encoding ascii
    if($LASTEXITCODE){throw 'Could not generate chamber replay'}
    @('@echo off','cd /d "%~dp0" || exit /b 1','setlocal','set ISOLITH_ADAPTIVE=1',
        'if not exist "captures" mkdir "captures"',
        "EditorApp.exe --backend $backend --no-splash --scene assets/scenes/MountainCaves.scene --headless-size 960 540 --headless-camera 92 162 -275 --headless-pitch 0.08 --headless-pivot 12 --terrain-script config/chamber.json --exit-after-frame 841 --capture-dir captures",
        'exit /b %errorlevel%') | Set-Content "$pkg/ReplayLightingChamber.cmd" -Encoding ascii
    foreach($file in 'Lighting.md','ReplayLightingChamber.cmd','config/chamber.json'){
        $receipt.sha256[$file]=(Get-FileHash "$pkg/$file").Hash
    }
    Move-Item "$pkg/config/wave4.json" "$root/$name-build-inputs.json"
    $receipt | ConvertTo-Json -Depth 6 | Set-Content "$pkg/config/lighting.json"
    if($Archive){[IO.Compression.ZipFile]::CreateFromDirectory($pkg,"$root/ISOLITH-Lighting-$name.zip")}
}
