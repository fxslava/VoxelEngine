#requires -Version 7.3
param([string]$Variant='Meadow',[switch]$Prepare,[switch]$Verify,[switch]$Smoke)
$ErrorActionPreference='Stop'
$tree=Split-Path $PSScriptRoot
$lease=Split-Path $tree
$record=Get-Content "$lease.lease.json" -Raw | ConvertFrom-Json
$control="$lease/workers/control"
if($record.branch -ne (git -C $tree branch --show-current) -or
   $record.base -ne (git -C $control rev-parse HEAD)){throw 'Unexpected ISOLITH lease or control'}
$stock='Meadow','Grass','MountainCaves','LOD','Inspector','Painted','Simple','Stress'
$tour=Get-Content "$lease/demos/poses.json" -Raw | ConvertFrom-Json -AsHashtable
$replays='Flight','Excavate','Move','Tour'
$variants=@('Stalactites','Saturation') + $stock + @($stock | ForEach-Object {"Control$_"}) + @($tour.Keys | Where-Object {$_ -ne 'meadow'}) + $replays
$stamp="$lease/reports/evaluation.json"
function Get-EditorReceipt([string]$root) {
    $runtime="$root/out/dev/src/editor"
    $manifest=Get-Content "$runtime/inputs.json" -Raw | ConvertFrom-Json
    if($manifest.commit -ne (git -C $root rev-parse HEAD)){throw 'Resolve the current checkout first'}
    $hashes=[ordered]@{revision=$manifest.commit}
    $files=@('EditorDx12.exe','assets.tsv','Mountain.grass.f32')
    $files+=Get-ChildItem "$runtime/shaders" -File | Where-Object { $_.Name -match '^(grass|computeDensity)' } |
        Sort-Object Name | ForEach-Object { 'shaders/'+$_.Name }
    foreach($file in $files){$hashes[$file]=(Get-FileHash "$runtime/$file").Hash}
    $hashes
}
if($Prepare) {
    $receipts=[ordered]@{control=Get-EditorReceipt $control; voxel=Get-EditorReceipt $tree}
    $receipts | ConvertTo-Json | Set-Content $stamp
    $pwsh=(Get-Process -Id $PID).Path
    foreach($name in $variants) {
        @('@echo off','cd /d "%~dp0integration"',
          ('"'+$pwsh+'" -NoLogo -NoProfile -File tools\w151_launch.ps1 -Variant '+$name),
          'if errorlevel 1 pause') | Set-Content "$lease/Launch$name.cmd" -Encoding ascii
    }
    return
}
if($Variant -notin $variants){throw "Unknown variant $Variant"}
$base=$Variant -like 'Control*'
$name=$Variant -replace '^Control',''
$side=if($base){'control'}else{'voxel'}
$src=if($base){$control}else{$tree}
$runtime="$src/out/dev/src/editor"
$expected=(Get-Content $stamp -Raw | ConvertFrom-Json -AsHashtable)[$side]
if(((Get-EditorReceipt $src) | ConvertTo-Json) -ne ($expected | ConvertTo-Json)){throw 'Checkout or runtime changed since preparation'}
$library="$lease/Wave15Vegetation/library"
if(@(Get-ChildItem "$library/*.isodist").Count -ne 9){throw 'Expected all nine baked distributions'}
$scene='assets/scenes/Mountain.scene'
$camera=@(-105.47,32.24,17,.22,3)
$vars=@{ASSET_MAP="$runtime/assets.tsv";PROFILE='integrated';CAMERA_LIGHT='1';GEO_EVAL='0';GEO_DIRECT='1';MESH_MIB='512';VG_ALLOCATOR='2';DRED='1';DISTRIBUTIONS=$library;VSYNC='0';PRESET='9';QUALITY='2';EV='0'}
if($name -in $stock -or $name -eq 'Saturation') {
    if(!$base) { $vars.GRASS_VOXEL='1' }
    if($name -notin 'Grass','Painted') { $vars.MEADOW='1' }
    if($name -eq 'Simple') {$vars.GEO_EVAL='1'}
    if($name -eq 'MountainCaves') {$scene='assets/scenes/MountainCaves.scene'}
    if($name -eq 'Painted') {$scene="$lease/reports/$side/paint-timed/Meadow.scene"}
    if($name -eq 'Inspector') {$vars.INSPECT_ASSET='dist://FloweringGrass'}
    if($name -eq 'LOD') {$vars.GRASS_MODE='4';$vars.GRASS_REAL='1'}
    if($name -in 'Stress','Saturation') {
        if($name -eq 'Saturation') {
            $cfg=@{script="$lease/reports/voxel/stress-saturation-native-1080/actions.json"; frames=116}
            if(!(Test-Path $cfg.script)){throw 'Missing saturation actions'}
        }
        $vars.GRASS_MAX_PATCHES='1048576';$vars.GRASS_DENSITY='90';$vars.GRASS_THIN_FLOOR='1'
        $vars.GRASS_POOL_MIB0='576';$vars.GRASS_POOL_MIB1='224';$vars.GRASS_POOL_MIB2='90'
        $vars.GRASS_CUBES_PER_FRAME='768'
    }
} else {
    $scene="$lease/demos/Understory.scene"
    if($name -eq 'Stalactites') {
        $camera=$tour['ceiling']
        $vars.DISTRIBUTIONS="$lease/demos/calcite"
        if(!(Test-Path "$lease/demos/calcite/Rock.isodist")){throw 'Missing limestone library'}
    } elseif($name -in $replays) {
        $cfg=(Get-Content "$lease/demos/runs.json" -Raw | ConvertFrom-Json).cases.$name
        $camera=$cfg.camera
        if(!(Test-Path -LiteralPath $cfg.script)){throw 'Missing replay'}
    } else {$camera=$tour[$name.ToLowerInvariant()]}
}
if([IO.Path]::IsPathRooted($scene) -and !(Test-Path -LiteralPath $scene)){throw "Missing $scene"}
if($camera.Count -ne 5){throw 'Invalid pose'}
if($Verify){Write-Output "Verified $Variant"; return}
$profile=Join-Path $runtime 'private/w151'
[void][IO.Directory]::CreateDirectory($profile)
$start=[Diagnostics.ProcessStartInfo]::new("$runtime/EditorDx12.exe")
$start.WorkingDirectory=$runtime
$start.UseShellExecute=$false
foreach($key in @($start.Environment.Keys)){if($key -like 'ISOLITH_*'){[void]$start.Environment.Remove($key)}}
foreach($key in 'APPDATA','LOCALAPPDATA','TMP','TEMP'){$start.Environment[$key]=$profile}
foreach($entry in $vars.GetEnumerator()){$start.Environment["ISOLITH_"+$entry.Key]=$entry.Value}
foreach($arg in @('--no-splash','--scene',$scene,'--initial-camera')+$camera){$start.ArgumentList.Add([string]$arg)}
# The fixed viewport applies each scripted pitch. Interactive navigation
# deliberately preserves user rotation when moving the camera.
if($name -in 'Tour','Flight','Saturation') {
    $factor=if($Smoke){1}elseif($name -eq 'Tour'){6}else{4}
    $actions=Get-Content -LiteralPath $cfg.script -Raw | ConvertFrom-Json
    foreach($a in $actions){$a.atFrame*=$factor}
    $play=Join-Path $profile "preview-$name-$PID.json"
    $actions | ConvertTo-Json -Depth 12 | Set-Content -LiteralPath $play
    foreach($arg in '--terrain-script',$play,'--exit-after-frame',($cfg.frames*$factor)){
        $start.ArgumentList.Add([string]$arg)
    }
    $start.Environment['ISOLITH_FIXED_REPLAY']='1'
} elseif($name -in $replays) {
    foreach($arg in '--terrain-script',$cfg.script){$start.ArgumentList.Add($arg)}
}
if($Smoke -and $name -notin 'Tour','Flight','Saturation'){foreach($arg in '--exit-after-frame','70'){ $start.ArgumentList.Add($arg) }}
Set-Location $tree
& "$HOME/.codex/skills/isolith-workspace/scripts/isolith_slot.ps1" benchmark -Slot (Split-Path $lease -Leaf) -Session $record.session -Run {
    $process=[Diagnostics.Process]::Start($start)
    $process.WaitForExit()
    if($process.ExitCode){throw "Editor exit $($process.ExitCode)"}
}
