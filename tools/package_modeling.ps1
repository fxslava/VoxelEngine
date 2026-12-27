#requires -Version 7.3
param([Parameter(Mandatory)][string]$Destination,[Parameter(Mandatory)][string]$Mountain,
      [Parameter(Mandatory)][string]$Field,[Parameter(Mandatory)][string]$Section,
      [Parameter(Mandatory)][string]$Evidence,[switch]$Archive)
$ErrorActionPreference='Stop'
$root=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
& "$PSScriptRoot/package_wave6.ps1" -Destination $root -Mountain $Mountain -Field $Field -Section $Section
$report=New-Item "$root/Comparison" -ItemType Directory
New-Item "$report/frames","$report/logs" -ItemType Directory | Out-Null
Copy-Item tools/mountain_compare.html "$report/index.html"
Copy-Item docs/wave71-guide.md "$report/Guide.md"
Copy-Item docs/architecture/hybrid-modeling.md "$report/Architecture.md"
foreach($tool in 'gate','gallery'){
    python -B "$PSScriptRoot/mountain_$tool.py" $report.FullName
    if($LASTEXITCODE){throw "Could not generate $tool"}
}
foreach($backend in 'cuda','dx12'){
    $gate,$cold,$gallery,$cross=if($backend -eq 'cuda'){
        'cudagate','cudagaterestart','galleryC2','dx12open2'
    }else{'dxdebug','dxdebugrestart','galleryD2','cudaopen2'}
    foreach($n in 350,465,580,695,830,1420){
        Copy-Item "$Evidence/$gate/frame-$n.png" "$report/frames/$backend-$n.png"
    }
    foreach($n in 625,780,930,1130,1520){
        Copy-Item "$Evidence/$gallery/frame-$n.png" "$report/frames/$backend-$n.png"
    }
    Copy-Item "$Evidence/$cold/frame-375.png" "$report/frames/$backend-375.png"
    Copy-Item "$Evidence/$cross/frame-350.png" "$report/frames/$backend-3500.png"
    foreach($run in $gate,$cold,$gallery,$cross,"$($backend)original","$($backend)reoriginal","$($backend)mixed","$($backend)height","$($backend)sculpt"){
        $log=Get-Content "$Evidence/$run/engine.log" -Raw
        if($log -notmatch 'Frame limit reached' -or $log -match '\[error\]|\[critical\]|broken chains [1-9]'){throw "Check run $run"}
        ($log -split '\r?\n') -match '\[(TerrainSample|ModelScript|ModelSelection|ModelCapture|Bake|LayerScript)\]|Frame limit|save-scene' |
            Set-Content "$report/logs/$run.txt"
    }
    $name=if($backend -eq 'cuda'){'Portable'}else{'DX12'}
    $pkg="$root/$name"
    $receipt=Get-Content "$pkg/config/wave6.json" -Raw | ConvertFrom-Json -AsHashtable
    $receipt.wave='7.1'
    foreach($key in 'gate','gallery','continue','mixed'){
        Copy-Item "$report/$key.json" "$pkg/config/$key.json"
    }
    foreach($item in 'LaunchMountain','LaunchGallery','LaunchCut','ReplayGate','ReplayGallery','ReplayMixed'){
        $inside=$item -in 'LaunchGallery','LaunchCut'
        $stem=if($inside){'Section'}else{'MountainVirtual'}
        $z=if($inside){-284}else{-350}
        $start=@('@echo off','cd /d "%~dp0" || exit /b 1','setlocal','set ISOLITH_ADAPTIVE=1')
        $cli="EditorApp.exe --scene assets/scenes/$stem.scene "
        if($item.StartsWith('Replay')){
            $script=$item.Substring(6).ToLowerInvariant()
            $frames=@{gate=1420;gallery=1610;mixed=185}[$script]
            $start+='if not exist "captures" mkdir "captures"'
            $cli+="--headless-size 960 540 --headless-camera 92 162 $z --headless-pitch 0 --headless-pivot 40 --terrain-script config/$script.json --exit-after-frame $frames --capture-dir captures"
        }else{$cli+="--initial-camera 92 162 $z 0 40"}
        $start+="$cli %* --backend $backend"
        $start+='exit /b %errorlevel%'
        $start | Set-Content "$pkg/$item.cmd" -Encoding ascii
    }
    Copy-Item "$report/Guide.md","$report/Architecture.md" $pkg
    foreach($file in Get-ChildItem "$pkg/*.cmd","$pkg/*.md","$pkg/config/*.json" -File){
        if($file.Name -eq 'wave6.json'){continue}
        $key=[IO.Path]::GetRelativePath($pkg,$file.FullName).Replace('\','/')
        $receipt.sha256[$key]=(Get-FileHash $file.FullName).Hash
    }
    $receipt | ConvertTo-Json -Depth 6 | Set-Content "$pkg/config/wave6.json"
    if($Archive){
        [IO.Compression.ZipFile]::CreateFromDirectory($pkg,"$root/ISOLITH-7.1-$name.zip",[IO.Compression.CompressionLevel]::Fastest,$false)
    }
}
foreach($log in 'dx-num','cu-num','host-num'){
    Copy-Item "$Evidence/$log.log" "$report/logs/"
}
Copy-Item "$Evidence/validation.txt" "$report/"
@('@echo off','cd /d "%~dp0" || exit /b 1','start "" "Comparison\index.html"') |
    Set-Content "$root/Compare.cmd" -Encoding ascii
