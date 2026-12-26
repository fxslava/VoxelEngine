#requires -Version 7.3
param([Parameter(Mandatory)][string]$Destination,[Parameter(Mandatory)][string]$Mountain,
      [Parameter(Mandatory)][string]$Field,[switch]$Archive)
$ErrorActionPreference='Stop'
$root=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
$head=git rev-parse HEAD
if(Test-Path $root){throw "Existing destination $root"}
& "$PSScriptRoot/package_wave4.ps1" -Destination $root -Mountain $Mountain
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
    $receipt=Get-Content "$pkg/config/wave4.json" -Raw | ConvertFrom-Json -AsHashtable
    foreach($file in 'LaunchMountain.cmd','assets/scenes/MountainVirtual.w6.json','assets/scenes/Mountain.w6f'){
        $receipt.sha256[$file]=(Get-FileHash "$pkg/$file").Hash
    }
    if ($name -eq 'DX12' -and (Get-ChildItem "$pkg/shaders" -Filter '*.ptx')){throw 'Unexpected CUDA kernel'}
    if ($name -eq 'Portable' -and !(Test-Path "$pkg/shaders/w6Material.ptx")){throw 'Missing CUDA decoder'}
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
if ((git rev-parse HEAD) -ne $head){throw 'Source changed during package build'}
