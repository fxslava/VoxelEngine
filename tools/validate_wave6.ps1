#requires -Version 7.3
[CmdletBinding()]
param([string]$Package,[string]$Backend,[string]$Proof,[string]$Scene='MountainVirtual')
$ErrorActionPreference='Stop'
function Test-EditorPackage([string]$Folder,[string]$Mode,[string]$Output,[string]$Stem) {
    $Folder=(Resolve-Path $Folder).Path
    $manifest=Get-Content -Raw "$Folder/config/wave6.json" | ConvertFrom-Json -AsHashtable
    foreach($name in $manifest.sha256.Keys){
        if((Get-FileHash -LiteralPath "$Folder/$name").Hash -ne $manifest.sha256[$name]){
            throw "Hash mismatch $name"
        }
    }
    if ($manifest.cuda -eq 'OFF' -and ((Test-Path "$Folder/EditorCuda.exe") -or
        (Get-ChildItem "$Folder/shaders" -Filter '*.ptx'))){throw 'Unexpected CUDA files in native edition'}
    if(Get-ChildItem "$Folder/assets" -File -Recurse | Where-Object Name -Match 'Mountain_(Albedo|Norm)|\.r32$'){
        throw 'Source data present in runtime'
    }
    $output=(New-Item $Output -ItemType Directory).FullName
    $env:LOCALAPPDATA=(New-Item "$output/profile" -ItemType Directory).FullName
    $env:ISOLITH_MATERIAL_TRACE="$output/materials.csv"
    $env:ISOLITH_ADAPTIVE='1'
    $env:PATH="$env:SystemRoot\System32;$env:SystemRoot"
    $pose=if($Stem -eq 'SplineGallery'){'101 222 -484 --headless-pitch 0.62 --headless-pivot 165'}elseif($Stem -eq 'Section'){'92 188 -308 --headless-pitch 0.18 --headless-pivot 15'}else{'92 243 -570 --headless-pitch 0.21 --headless-pivot 280'}
    $cli="--backend $Mode --scene assets/scenes/$Stem.scene --headless-size 960 540 --headless-camera $pose --exit-after-frame 200 --capture-dir ""$output"""
    $proc=Start-Process -FilePath "$Folder/EditorApp.exe" -WorkingDirectory $Folder -WindowStyle Hidden -ArgumentList $cli -PassThru -Wait -RedirectStandardError "$output/backend.txt"
    Copy-Item -LiteralPath "$Folder/logs/engine.log" -Destination "$output/engine.log"
    if($proc.ExitCode -ne 0){throw "Editor exit $($proc.ExitCode) in $Mode"}
    $log=Get-Content -Raw "$output/engine.log"
    $selection=Get-Content -Raw "$output/backend.txt"
    $expected=if($Mode -eq 'cuda'){'CUDA'}else{'DX12 Compute'}
    if(!$selection.Contains("[Backend] $expected (forced)") -or $log -match '\[error\]|\[critical\]|broken chains [1-9]' -or
       $log -notmatch 'Frame limit reached' -or $log -notmatch '\[Materials\].*Mountain.w6f' -or
       (Get-Item "$output/frame-200.png").Length -lt 10000){throw "Editor smoke failed $Mode"}
    $rows=Import-Csv "$output/materials.csv" | Sort-Object {[int]$_.frame}
    if($rows.Count -ne 200 -or ($rows | Measure-Object generated -Sum).Sum -lt 1 -or
        [int]$rows[-1].hits -lt 1 -or ($rows | Measure-Object feedback_overflow -Sum).Sum -ne 0){throw 'Invalid residency'}
    "PASS $Mode $Stem, $($rows.Count) frames, $($rows[-1].active) resident bricks, $($rows[-1].pending) pending"
}
$savedPath=$env:PATH
$savedLocal=$env:LOCALAPPDATA
$vars=Get-ChildItem Env: | Where-Object Name -Match '^ISOLITH_'
try{
    foreach($v in $vars){[Environment]::SetEnvironmentVariable($v.Name,$null)}
    if($Package){
        Test-EditorPackage $Package $Backend $Proof $Scene
        if ($Scene -eq 'Section' -and (Test-Path "$Package/LaunchSplineGallery.cmd")) {
            Test-EditorPackage $Package $Backend "$Proof-Splines" 'SplineGallery'
        }
    }else{
        $proofRoot=Join-Path $env:TEMP "ISOLITH-Wave6-$([guid]::NewGuid())"
        Test-EditorPackage "$PSScriptRoot/Portable" cuda "$proofRoot/CUDA" 'MountainVirtual'
        Test-EditorPackage "$PSScriptRoot/DX12" dx12 "$proofRoot/DX12" 'MountainVirtual'
        Test-EditorPackage "$PSScriptRoot/Portable" cuda "$proofRoot/CutCUDA" 'Section'
        Test-EditorPackage "$PSScriptRoot/DX12" dx12 "$proofRoot/Cut" 'Section'
        "Proof saved in $proofRoot"
    }
}finally{
    $env:PATH=$savedPath
    $env:LOCALAPPDATA=$savedLocal
    $env:ISOLITH_MATERIAL_TRACE=$null
    $env:ISOLITH_ADAPTIVE=$null
    foreach($v in $vars){[Environment]::SetEnvironmentVariable($v.Name,$v.Value)}
}
