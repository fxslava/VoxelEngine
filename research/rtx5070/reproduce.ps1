# Run from the leased sparse integration checkout in an x64 MSVC developer shell.
# Build and Audit are separate. Review validation/trajectory.html before measuring.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Slot,
      [Parameter(Mandatory)][string]$Session,
      [Parameter(Mandatory)][string]$RunDirectory,
      [string]$Sources,
      [ValidateSet('Legacy','ProximityFirst','CoverageFirst','MotionAdaptive')][string[]]$Finalists,
      [Parameter(Mandatory)][ValidateSet('Build','Audit','Owners','Reactive','Traverse','Editor','Hierarchy','Feedback','Adaptive','Screen','Finalists','Review')][string]$Phase)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$skill="$HOME/.codex/skills/isolith-workspace"
$slotTool="$skill/scripts/isolith_slot.ps1"
$id=@{Slot=$Slot;Session=$Session}
$root=(Resolve-Path ..).Path
$r=[IO.Path]::GetFullPath($RunDirectory,$pwd.Path)
if(!(Split-Path $root -Leaf).Equals($Slot) -or !$r.StartsWith("$root\",[StringComparison]::OrdinalIgnoreCase)){
    throw 'Require a directory inside the assigned lease'
}
$dst=$PSScriptRoot
$env:TMP=$env:TEMP=(New-Item -ItemType Directory -Force "$root/tmp").FullName
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONPATH="$pwd/tools;$dst"
$env:GEO_ADAPTER='RTX 5070'
if($Phase -eq 'Build'){
    python -B research/uhd630/check.py
    python -B "$skill/scripts/isolith_dev.py"
    New-Item -ItemType Directory $r | Out-Null
    $registry=Get-Content research/uhd630/evo/registry.json -Raw | ConvertFrom-Json
    $specs=foreach($entry in $registry){if($entry.id -in 'P7a','P14b'){"$($entry.id)=$($entry.commit)"}}
    if($specs.Count -ne 2){throw 'Missing generator source'}
    & $slotTool build @id -Run {
        $inputs=Get-Content out/dev/src/editor/inputs.json -Raw | ConvertFrom-Json
        $buildArgs=@{Icon=$inputs.assets.'assets/branding/ISOLITH.ico'.source;Jobs=9}
        if($Sources){$buildArgs.Sources=$Sources}
        ./tools/isolith_build.ps1 @buildArgs
        python -B tools/evolution/build.py $r @specs
        & "$dst/instrument.ps1" -Root "$r/hierarchy/instrument"
        foreach($bin in 'owners-bin','validated/instrument'){
            New-Item -ItemType Directory "$r/$bin" | Out-Null
            Copy-Item "$r/hierarchy/instrument/EditorDx12.exe" "$r/$bin"
        }
        foreach($name in 'P7a','P14b'){
            New-Item -ItemType Directory "$r/validated/$name" | Out-Null
            Copy-Item "$r/$name/geo*.hlsl*" "$r/validated/$name"
        }
        $frozen="$r/frozen-runtime"
        New-Item -ItemType Directory "$frozen/assets/scenes" | Out-Null
        foreach($pattern in 'assets.tsv','inputs.json','EditorApp.exe','EditorDx12.exe','*.dll','D3D12','shaders'){
            Copy-Item "out/dev/src/editor/$pattern" $frozen -Recurse
        }
        python -B "$dst/private_runtime.py" $r
        python -B "$dst/private_runtime.py" $r --adaptive
    }
    return
}
if($Phase -eq 'Audit'){
    & $slotTool benchmark @id -Run {python -B "$dst/validation/route.py" $r}
    python -B "$dst/validation/publish_routes.py" $r
    python -B "$dst/validation/check_routes.py" $r
    Write-Output "$r/validation/trajectory.html"
    return
}
python -B "$dst/validation/check_routes.py" $r
if($Phase -in 'Screen','Finalists'){
    $choice=@()
    if($Phase -eq 'Finalists'){
        if(!$Finalists){throw 'Name the selected flight policies with -Finalists'}
        $choice=@('--finalists')+$Finalists
    }
    & $slotTool benchmark @id -Run {python -B "$dst/flight.py" $r @choice}
    python -B "$dst/flight_reduce.py" $r @choice
    python -B "$dst/flight_report.py"
    node "$dst/check_flight.cjs"
    return
}
if($Phase -eq 'Review'){
    python -B "$dst/audit_stream.py" "$r/validated"
    python -B "$dst/finish.py" "$r/validated" --use-archived-gallery
    python -B "$dst/summary.py"
    python -B "$dst/convergence.py"
    python -B "$dst/hierarchy_reduce.py" $r "$r/hierarchy"
    python -B "$dst/scheduler_report.py"
    python -B "$dst/feedback_reduce.py" $r "$r/feedback"
    python -B "$dst/feedback_report.py"
    python -B "$dst/adaptive_reduce.py" $r "$r/adaptive"
    python -B "$dst/adaptive/critical.py"
    python -B "$dst/adaptive_report.py"
    python -B "$dst/report.py"
    node "$dst/check_feedback.cjs"
    node "$dst/check_adaptive.cjs"
    node "$dst/check_report.cjs"
    node "$dst/check_scheduler.cjs"
    return
}
& $slotTool benchmark @id -Run {
    switch($Phase){
        'Owners'    {python -B "$dst/owners.py" $r}
        'Reactive'  {python -B "$dst/sweep.py" "$r/validated"}
        'Traverse'  {python -B "$dst/traverse.py" "$r/validated"}
        'Editor'    {python -B "$dst/editor.py" "$r/validated" P7a P14b}
        'Feedback' {
            python -B "$dst/feedback_run.py" $r "$r/feedback"
            python -B "$dst/feedback_extra.py" $r
        }
        'Adaptive' {
            python -B "$dst/adaptive_run.py" $r "$r/adaptive"
            python -B "$dst/adaptive_hold.py" $r
        }
        'Hierarchy' {python -B "$dst/hierarchy_run.py" $r "$r/hierarchy"}
    }
}
