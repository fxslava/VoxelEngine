#requires -Version 7.3
[CmdletBinding()]
param(
    [ValidateSet('Mountain','MountainCaves','Grass','Baseline','Inspector','LOD','Painted','Entrance')]
    [string]$Variant='Mountain',
    [switch]$Prepare,
    [switch]$Verify,
    [switch]$Smoke
)
$ErrorActionPreference='Stop'
$root=Split-Path $PSScriptRoot
$slotRoot=Split-Path $root
$slot=Split-Path $slotRoot -Leaf
$record=Get-Content "$slotRoot.lease.json" -Raw | ConvertFrom-Json
$session=$record.session
if($record.branch -ne (git -C $root branch --show-current)){ throw 'Unexpected lease branch' }
$runtime=Join-Path $root 'out/dev/src/editor'
$reference=Join-Path $slotRoot 'workers/baseline/out/dev/src/editor'
$library=Join-Path $slotRoot 'Wave15Vegetation/library'
$receipt=Join-Path $slotRoot 'reports/evaluation.json'
function Get-EditorStamp($homeDir) {
    $manifest=Get-Content "$homeDir/inputs.json" -Raw | ConvertFrom-Json
    if($manifest.commit -ne (git -C $homeDir rev-parse HEAD)){throw 'Resolve assets after changing revisions'}
    $files=@('EditorDx12.exe','assets.tsv','Mountain.grass.f32','shaders/Mountain.vvf')
    $files+=Get-ChildItem "$homeDir/shaders" -File -Filter 'grass*' | ForEach-Object {'shaders/'+$_.Name}
    $result=[ordered]@{commit=$manifest.commit}
    foreach($path in $files){$result[$path]=(Get-FileHash "$homeDir/$path").Hash}
    return $result
}
$stamp=[ordered]@{integration=Get-EditorStamp $runtime; baseline=Get-EditorStamp $reference}
if($stamp.integration.'assets.tsv' -ne $stamp.baseline.'assets.tsv'){throw 'Mismatched maps'}
if($Prepare) {
    $stamp | ConvertTo-Json | Set-Content $receipt
    foreach($name in 'Mountain','MountainCaves','Grass','Baseline','Inspector','LOD','Painted','Entrance') {
        @(
            '@echo off'
            'cd /d "%~dp0integration"'
            ('pwsh -NoLogo -NoProfile -File tools\w15_launch.ps1 -Variant '+$name)
            'if errorlevel 1 pause'
        ) | Set-Content "$slotRoot/Launch$name.cmd" -Encoding ascii
    }
    return
}
if(($stamp | ConvertTo-Json) -ne (Get-Content $receipt -Raw).Trim()){throw 'Editor, map, shader or checkout changed'}
$scene='assets/scenes/Mountain.scene'
$pose=@('-105.47','32.24','17','0.22','3')
if($Variant -in 'MountainCaves','Entrance'){$scene='assets/scenes/MountainCaves.scene'}
if($Variant -eq 'Entrance'){$pose=@('468','32','-349','0.8','30')}
if($Variant -eq 'Painted'){$scene=Join-Path $slotRoot 'reports/paint-timed/Meadow.scene'}
if($Variant -eq 'Baseline'){$runtime=$reference}
if($Variant -notin 'Baseline','Grass' -and @(Get-ChildItem $library -Filter '*.isodist').Count -lt 9){throw 'Incomplete meadow library'}
$profile=Join-Path $runtime 'private/w15'
[void][IO.Directory]::CreateDirectory($profile)
$start=[Diagnostics.ProcessStartInfo]::new("$runtime/EditorDx12.exe")
$start.UseShellExecute=$false
$start.WorkingDirectory=$runtime
foreach($arg in @('--no-splash','--scene',$scene,'--initial-camera')+$pose){$start.ArgumentList.Add($arg)}
foreach($key in @($start.Environment.Keys)){if($key -like 'ISOLITH_*'){[void]$start.Environment.Remove($key)}}
foreach($key in 'APPDATA','LOCALAPPDATA','TMP','TEMP'){$start.Environment[$key]=$profile}
$vars=@{ASSET_MAP="$runtime/assets.tsv";PROFILE='integrated';CAMERA_LIGHT='1';GEO_EVAL='0';GEO_DIRECT='1';MESH_MIB='512';VG_ALLOCATOR='2';DRED='1'}
if($Variant -ne 'Baseline'){$vars.DISTRIBUTIONS=$library}
if($Variant -notin 'Baseline','Grass','Painted'){$vars.MEADOW='1'}
if($Variant -eq 'LOD'){$vars.GRASS_MODE='4';$vars.GRASS_REAL='1'}
if($Variant -eq 'Inspector'){$vars.INSPECT_ASSET='dist://FloweringGrass'}
foreach($pair in $vars.GetEnumerator()){$start.Environment["ISOLITH_"+$pair.Key]=$pair.Value}
if($Smoke){
    $capture=Join-Path $slotRoot ("reports/launch-"+$Variant+"-"+[DateTime]::UtcNow.Ticks)
    [void][IO.Directory]::CreateDirectory($capture)
    foreach($arg in @('--exit-after-frame','60','--capture-dir',$capture)){$start.ArgumentList.Add($arg)}
}
if($Verify){Write-Output "Verified $Variant"; return}
& "$PSScriptRoot/isolith_slot.ps1" benchmark -Slot $slot -Session $session -Run {
    $process=[Diagnostics.Process]::Start($start)
    $process.WaitForExit()
    if($process.ExitCode){throw "Editor exit $($process.ExitCode)"}
    if($Smoke -and (!(Test-Path "$capture/frame-60.png") -or
        !(Select-String -Quiet -SimpleMatch 'Frame limit reached' -Path "$runtime/logs/engine.log"))){
        throw 'Missing capture or editor shutdown receipt'
    }
}
