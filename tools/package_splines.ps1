# Additional review inputs live outside the repository. No artist journal
# or capture is looked up implicitly when building historical editions.
param([string]$Package,[string]$Inputs,[System.Collections.IDictionary]$Receipt)
$ErrorActionPreference='Stop'
function Copy-SplineFile([string]$Source,[string]$Relative) {
    $target=Join-Path $Package $Relative
    [void][IO.Directory]::CreateDirectory((Split-Path -Parent $target))
    Copy-Item -LiteralPath $Source -Destination $target
    $Receipt.sha256[$Relative]=(Get-FileHash -LiteralPath $target).Hash
    if ($Receipt.sha256[$Relative] -ne (Get-FileHash -LiteralPath $Source).Hash) {throw "Copy failed for $Relative"}
}
function Write-SplineLauncher([string]$Name,[string]$ArgsLine,[string]$Backend='auto',[switch]$Contact) {
    $path=Join-Path $Package "$Name.cmd"
    @('@echo off','setlocal','cd /d "%~dp0" || exit /b 1'
      if ($Contact) { 'set "ISOLITH_CONTACT=nested"' }
      "EditorApp.exe --backend $Backend $ArgsLine %*"
      'exit /b %errorlevel%') |
        Set-Content -LiteralPath $path -Encoding ascii
    $Receipt.sha256["$Name.cmd"]=(Get-FileHash -LiteralPath $path).Hash
}
foreach($stem in 'SplineGallery','LongRun'){
    $scene=Get-Content "$Inputs/$stem.scene" -Raw | ConvertFrom-Json
    $snap=$scene.voxelSnapshot
    $blob="$stem.layers/$($snap.id)/terrain.vta"
    if($snap.id -notmatch '^[a-f0-9]{16}$' -or
       (Get-Item "$Inputs/$blob").Length -ne $snap.files.'terrain.vta'.bytes -or
       !(($scene.entities | Where-Object voxelSpline).Count -or ($scene.entities.voxelSpline))) {throw "Invalid $stem"}
    if($stem -eq 'SplineGallery' -and !($scene.voxelLayerSettings | Where-Object baked)) {throw 'Missing baked layer'}
    foreach($part in "$stem.scene","$stem.w6.json",$blob){
        Copy-SplineFile "$Inputs/$part" "assets/scenes/$part"
    }
}
foreach($file in Get-ChildItem "$Inputs/comparison" -File -Filter '*.png'){
    Copy-SplineFile $file.FullName "comparison/$($file.Name)"
}
foreach($backend in 'cuda','dx12'){
    foreach($shot in 'wide','base','381','491','601','711','821','edit','settled'){
        if(!(Test-Path "$Package/comparison/$backend-$shot.png")){throw "Missing $backend $shot"}
    }
}
Copy-SplineFile "$PSScriptRoot/spline_compare.html" 'Compare.html'
Copy-SplineFile "$PSScriptRoot/../docs/wave711-guide.md" 'Modeling.md'
Copy-SplineFile "$PSScriptRoot/../docs/wave711-report.md" 'Architecture.md'
Copy-SplineFile "$PSScriptRoot/../docs/wave71-guide.md" 'Modeling-71.md'
Copy-SplineFile "$PSScriptRoot/spline_stress.json" 'config/spline_stress.json'
Copy-SplineFile "$PSScriptRoot/spline_verify.json" 'config/spline_verify.json'
Copy-SplineFile "$PSScriptRoot/../docs/wave711-diagnostics.md" 'CrashReport.md'
& "$PSScriptRoot/spline_churn.ps1" -Destination "$Package/config/spline_churn.json"
$Receipt.sha256['config/spline_churn.json']=(Get-FileHash "$Package/config/spline_churn.json").Hash
$gallery='--scene assets/scenes/SplineGallery.scene --initial-camera 101 222 -484 0.62 165'
Write-SplineLauncher LaunchSplineGallery $gallery
Write-SplineLauncher DiagnoseSplineGallery "$gallery --dred" dx12
Write-SplineLauncher ReplaySplineGizmos '--no-splash --scene assets/scenes/MountainVirtual.scene --headless-size 1280 720 --headless-camera 92 185 -344 --headless-pitch 0 --headless-pivot 40 --exercise-spline-gizmos --capture-dir captures' -Contact
Write-SplineLauncher ReplaySplineEdits '--no-splash --scene assets/scenes/SplineGallery.scene --headless-size 960 540 --headless-camera 92 187 -405 --headless-pitch 0.1 --headless-pivot 40 --terrain-script config/spline_churn.json --exit-after-frame 300 --capture-dir captures' -Contact
Write-SplineLauncher LaunchMountainCaves '--scene assets/scenes/Section.scene --initial-camera 92 162 -284 0 15'
Write-SplineLauncher LaunchLongRun '--scene assets/scenes/LongRun.scene --initial-camera 0 140 -54 0.1 40'
Write-SplineLauncher ReplaySplineGallery '--scene assets/scenes/SplineGallery.scene --headless-size 960 540 --headless-camera 92 187 -405 --headless-pitch 0.1 --headless-pivot 40 --terrain-script config/spline_verify.json --exit-after-frame 855 --capture-dir captures'
Write-SplineLauncher ReplayLongRun '--scene assets/scenes/LongRun.scene --headless-size 960 540 --headless-camera 0 140 -54 --headless-pitch 0.1 --headless-pivot 40 --terrain-script config/spline_stress.json --exit-after-frame 300 --capture-dir captures'
$Receipt['evaluation']='7.1.1'
