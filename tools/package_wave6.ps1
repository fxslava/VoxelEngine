#requires -Version 7.3
param([Parameter(Mandatory)][string]$Destination,[Parameter(Mandatory)][string]$Mountain,
      [Parameter(Mandatory)][string]$Field,[string]$Section,[switch]$Archive,
      [string]$Example,[string]$CudaBuild='out/w4-cu',[string]$DxBuild='out/w4-dx')
$ErrorActionPreference='Stop'
$root=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
$head=git rev-parse HEAD
if(Test-Path $root){throw "Existing destination $root"}
& "$PSScriptRoot/package_wave4.ps1" -Destination $root -Mountain $Mountain -Example $Example -CudaBuild $CudaBuild -DxBuild $DxBuild
foreach($name in 'Portable','DX12'){
    $pkg="$root/$name"
    $scenes="$pkg/assets/scenes"
    Copy-Item -LiteralPath $Field -Destination "$scenes/Mountain.w6f"
    [ordered]@{version=1;enabled=$true;field='Mountain.w6f';seed=7349;lod=5;components=32;gain=1;view=0} |
        ConvertTo-Json | Set-Content "$scenes/MountainVirtual.w6.json"
    $launch=@('@echo off','cd /d "%~dp0" || exit /b 1',
        'EditorApp.exe --backend auto --scene assets/scenes/MountainVirtual.scene --initial-camera 92 243 -570 0.21 280 --show-sculpt %*',
        'exit /b %errorlevel%')
    $launch|Set-Content "$pkg/LaunchMountain.cmd" -Encoding ascii
    Copy-Item "$PSScriptRoot/w6_route.json" "$pkg/config/route.json"
    @('@echo off','cd /d "%~dp0" || exit /b 1','setlocal','set ISOLITH_ADAPTIVE=1',
        'EditorApp.exe --backend auto --scene assets/scenes/MountainVirtual.scene --headless-size 1280 720 --headless-camera 92 243 -570 --headless-pitch 0.21 --headless-pivot 280 --terrain-script config/route.json --exit-after-frame 540 %*',
        'exit /b %errorlevel%') | Set-Content "$pkg/ReplayRoute.cmd" -Encoding ascii
    $receipt=Get-Content "$pkg/config/wave4.json" -Raw | ConvertFrom-Json -AsHashtable
    foreach($file in 'ReplayRoute.cmd','config/route.json','LaunchMountain.cmd','assets/scenes/MountainVirtual.w6.json','assets/scenes/Mountain.w6f'){
        $receipt.sha256[$file]=(Get-FileHash "$pkg/$file").Hash
    }
    if ($name -eq 'DX12' -and (Get-ChildItem "$pkg/shaders" -Filter '*.ptx')){throw 'Unexpected CUDA kernel'}
    if ($name -eq 'Portable' -and !(Test-Path "$pkg/shaders/w6Material.ptx")){throw 'Missing CUDA decoder'}
    if($Section) {
        # The editor's Save As creates an independent journal and recipe.
        # Only rewrite its relative path to the field inside this package.
        $snap=(Get-Content $Section -Raw|ConvertFrom-Json).voxelSnapshot
        $data=[IO.Path]::ChangeExtension((Resolve-Path $Section).Path,'layers')+'/'+$snap.id+'/terrain.vta'
        if($snap.id -notmatch '^[a-f0-9]{16}$' -or (Get-Item $data).Length -ne $snap.files.'terrain.vta'.bytes){throw 'Invalid saved excavation'}
        New-Item "$scenes/Section.layers/$($snap.id)" -ItemType Directory | Out-Null
        Copy-Item $data "$scenes/Section.layers/$($snap.id)/terrain.vta"
        Copy-Item $Section "$scenes/Section.scene"
        Copy-Item "$scenes/MountainVirtual.w6.json" "$scenes/Section.w6.json"
        $launch[2]='EditorApp.exe --backend auto --scene assets/scenes/Section.scene --initial-camera 92 188 -308 0.18 15 --show-sculpt %*'
        $launch | Set-Content "$pkg/LaunchCut.cmd" -Encoding ascii
        foreach($file in 'LaunchCut.cmd','assets/scenes/Section.scene','assets/scenes/Section.w6.json',"assets/scenes/Section.layers/$($snap.id)/terrain.vta"){
            $receipt.sha256[$file]=(Get-FileHash "$pkg/$file").Hash
        }
    }
    # Save As can embed a path relative to the author's working directory.
    # Rebase only staged copies and account for both documents in the receipt.
    foreach ($stem in 'MountainVirtual','Section') {
        $scenePath="$scenes/$stem.scene"
        if (!(Test-Path -LiteralPath $scenePath)) { continue }
        $sceneDoc=[System.Text.Json.Nodes.JsonNode]::Parse([IO.File]::ReadAllText($scenePath))
        $recipe=$sceneDoc['virtualMaterial']
        $source=if ($stem -eq 'Section') { $Section } else { $Mountain }
        $sidecar=[IO.Path]::ChangeExtension((Resolve-Path -LiteralPath $source).Path,'w6.json')
        if (Test-Path -LiteralPath $sidecar) {
            $saved=[System.Text.Json.Nodes.JsonNode]::Parse([IO.File]::ReadAllText($sidecar))
            if ($null -eq $recipe -or ($saved['overrideSnapshot'] -and
                    [string]$saved['overrideSnapshot'] -ceq [string]$sceneDoc['voxelSnapshot']['id'])) {
                [void]$saved.Remove('overrideSnapshot')
                $recipe=$saved
                if ($null -ne $sceneDoc['virtualMaterial']) { $sceneDoc['virtualMaterial']=$recipe }
            }
        }
        if ($null -eq $recipe) { continue } # Legacy geometry-only sample uses the package default.
        if ([string]$recipe['field']) {
            $recipe['field']=[System.Text.Json.Nodes.JsonValue]::Create('Mountain.w6f')
        }
        if ($null -ne $sceneDoc['virtualMaterial']) {
            [IO.File]::WriteAllText($scenePath,$sceneDoc.ToJsonString())
        }
        [IO.File]::WriteAllText("$scenes/$stem.w6.json",$recipe.ToJsonString())
        foreach ($file in "assets/scenes/$stem.scene","assets/scenes/$stem.w6.json") {
            $receipt.sha256[$file]=(Get-FileHash "$pkg/$file").Hash
        }
    }
    if ($env:ISOLITH_SPLINE_INPUTS) {
        if (!$Section) {throw 'Provide the Mountain caves section for spline review'}
        & "$PSScriptRoot/package_splines.ps1" -Package $pkg -Inputs $env:ISOLITH_SPLINE_INPUTS -Receipt $receipt
    }
    $receipt['wave']=6
    $receipt | ConvertTo-Json -Depth 6 | Set-Content "$pkg/config/wave6.json"
    Move-Item -LiteralPath "$pkg/config/wave4.json" -Destination "$root/$name-build-inputs.json"
    if($Archive){
        [IO.Compression.ZipFile]::CreateFromDirectory($pkg,"$root/ISOLITH-Wave6-$name.zip")
    }
}
foreach($entry in 'LaunchMountain','LaunchMountainDX12'){
    $folder=if($entry -eq 'LaunchMountain'){'Portable'}else{'DX12'}
    @('@echo off','cd /d "%~dp0" || exit /b 1',('call "'+$folder+'\LaunchMountain.cmd" %*'),'exit /b %errorlevel%') |
        Set-Content "$root/$entry.cmd" -Encoding ascii
}
if($Section){
    @('@echo off','cd /d "%~dp0" || exit /b 1','call "Portable\LaunchCut.cmd" %*','exit /b %errorlevel%') |
        Set-Content "$root/LaunchCut.cmd" -Encoding ascii
}
if ($env:ISOLITH_SPLINE_INPUTS) {
    foreach ($entry in 'LaunchSplineGallery','LaunchMountainCaves','LaunchLongRun') {
        @('@echo off','cd /d "%~dp0" || exit /b 1',('call "Portable\'+$entry+'.cmd" %*'),'exit /b %errorlevel%') |
            Set-Content "$root/$entry.cmd" -Encoding ascii
    }
    foreach ($entry in 'LaunchSplineGallery','DiagnoseSplineGallery') {
        @('@echo off','cd /d "%~dp0" || exit /b 1',('call "DX12\'+$entry+'.cmd" %*'),'exit /b %errorlevel%') |
            Set-Content "$root/${entry}DX12.cmd" -Encoding ascii
    }
    foreach ($entry in 'Modeling.md','Architecture.md','CrashReport.md','Compare.html','comparison') {
        Copy-Item "$root/Portable/$entry" "$root/$entry" -Recurse
    }
}
Copy-Item "$PSScriptRoot/validate_wave6.ps1" "$root/Validate.ps1"
@('@echo off','cd /d "%~dp0" || exit /b 1','pwsh -NoProfile -File "%~dp0Validate.ps1"','exit /b %errorlevel%') |
    Set-Content "$root/Validate.cmd" -Encoding ascii
if ((git rev-parse HEAD) -ne $head){throw 'Source changed during package build'}
