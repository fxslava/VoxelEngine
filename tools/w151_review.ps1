#requires -Version 7.3
param([ValidateSet('Sculpt','Excavate','Floor','Wall','Ceiling','Normals','Stalactites')]
      [string]$Variant='Sculpt',[switch]$Prepare,[switch]$Smoke,[switch]$Verify)
$ErrorActionPreference='Stop'
$tree=Split-Path $PSScriptRoot
$slot=Split-Path $tree
$record=Get-Content "$slot.lease.json" -Raw | ConvertFrom-Json
$runtime="$tree/out/dev/src/editor"
$baseline=Join-Path (Split-Path $slot) 'S03'
$origin="$baseline/reports/demos/excavate"
$settings=Get-Content "$origin/run.json" -Raw | ConvertFrom-Json -AsHashtable
if($record.branch -ne (git -C $tree branch --show-current)){throw 'Checkout does not match lease'}
if((Get-FileHash "$baseline/demos/Understory.scene").Hash -ne $settings.source){throw 'Changed baseline scene'}
if($Prepare) {
    $pwsh=(Get-Process -Id $PID).Path
    foreach($name in 'Sculpt','Excavate','Floor','Wall','Ceiling','Normals','Stalactites') {
        @('@echo off','cd /d "%~dp0integration"',
          ('"'+$pwsh+'" -NoLogo -NoProfile -File tools\w151_review.ps1 -Variant '+$name),
          'if errorlevel 1 pause') | Set-Content "$slot/Launch$name.cmd" -Encoding ascii
    }
    return
}
$key=switch($Variant) {
    'Floor' {'lower'}
    'Wall' {'wall'}
    {$_ -in 'Ceiling','Normals','Stalactites'} {'ceiling'}
    default {'sculpt'}
}
$pose=(Get-Content "$baseline/demos/poses.json" -Raw | ConvertFrom-Json -AsHashtable)[$key]
if($pose.Count -ne 5){throw 'Invalid pose'}
$dir=Join-Path $slot ('manual-'+[guid]::NewGuid().ToString('N'))
$scene=Join-Path $dir 'Understory.scene'
$doc=Get-Content "$baseline/demos/Understory.scene" -Raw | ConvertFrom-Json -AsHashtable -Depth 100
foreach($row in $doc.proceduralMaterials.distributions){
    if($row.name -eq 'ShortGrass'){$row.slope=@(0,55)}
    if($Variant -eq 'Normals'){
        $row.enabled=$row.uri -eq 'builtin://Grass'
        $row.slope=@(0,180)
        $row.weight=1.0
    }
}
$start=[Diagnostics.ProcessStartInfo]::new("$runtime/EditorDx12.exe")
$start.WorkingDirectory=$runtime
$start.UseShellExecute=$false
foreach($k in @($start.Environment.Keys)){if($k -like 'ISOLITH_*'){[void]$start.Environment.Remove($k)}}
foreach($e in $settings.settings.GetEnumerator()){
    if($e.Key -notmatch 'TRACE|FIXED_REPLAY|GRASS_PROFILE'){$start.Environment[$e.Key]=$e.Value}
}
foreach($k in 'APPDATA','LOCALAPPDATA','TMP','TEMP'){$start.Environment[$k]=$dir}
$start.Environment['ISOLITH_ASSET_MAP']="$dir/assets.tsv"
if($Variant -eq 'Stalactites'){$start.Environment['ISOLITH_DISTRIBUTIONS']="$baseline/demos/calcite"}
if($Variant -eq 'Normals'){$start.Environment['ISOLITH_GRASS_MODE']='2'}
foreach($arg in @('--no-splash','--scene',$scene,'--initial-camera')+$pose){$start.ArgumentList.Add([string]$arg)}
if($Variant -eq 'Excavate'){
    foreach($arg in '--terrain-script',"$origin/actions.json"){$start.ArgumentList.Add($arg)}
}
$start.RedirectStandardOutput=[bool]$Smoke
$start.RedirectStandardError=[bool]$Smoke
if($Smoke){foreach($arg in '--exit-after-frame','95'){$start.ArgumentList.Add($arg)}}
if(!(Test-Path $start.FileName)){throw 'Build the editor first'}
if($Verify){Write-Output "Verified $Variant";return}
Set-Location $tree
& "$HOME/.codex/skills/isolith-workspace/scripts/isolith_slot.ps1" benchmark -Slot (Split-Path $slot -Leaf) -Session $record.session -Run {
    [void][IO.Directory]::CreateDirectory($dir)
    $doc | ConvertTo-Json -Depth 100 -Compress | Set-Content $scene -Encoding utf8
    Copy-Item -LiteralPath "$baseline/demos/Understory.w6.json" -Destination $dir
    $map=foreach($line in Get-Content "$runtime/assets.tsv"){
        $k,$v=$line.Split([char]9,2)
        (Join-Path $runtime $k)+[char]9+$v
    }
    $map+=foreach($f in Get-ChildItem "$baseline/demos/Understory.layers" -Recurse -File){
        (Join-Path $dir ([IO.Path]::GetRelativePath("$baseline/demos",$f.FullName)))+[char]9+$f.FullName
    }
    $map | Set-Content "$dir/assets.tsv" -Encoding utf8
    $process=[Diagnostics.Process]::Start($start)
    if($start.RedirectStandardOutput){
        $stdout=$process.StandardOutput.ReadToEndAsync()
        $stderr=$process.StandardError.ReadToEndAsync()
    }
    $process.WaitForExit()
    if($start.RedirectStandardOutput){
        [IO.File]::WriteAllText("$dir/output.log",$stdout.Result+$stderr.Result)
        Copy-Item -LiteralPath "$runtime/logs/engine.log" -Destination $dir
    }
    if($process.ExitCode){throw "Editor exit $($process.ExitCode)"}
    if($start.RedirectStandardOutput -and !(Select-String -Quiet -Path "$dir/engine.log" -Pattern "Frame limit reached")){throw "Smoke run stopped early"}
}
