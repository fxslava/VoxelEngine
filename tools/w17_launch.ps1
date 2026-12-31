#requires -Version 7.3
param([ValidateSet('Mountain','MaterialGraph','HybridMountain','Excavation')][string]$Demo, [int]$ExitAfterFrame=0, [switch]$Control)
$ErrorActionPreference='Stop'
$repo=Split-Path $PSScriptRoot
$slotDir=Split-Path $repo
$lease=Get-Content -Raw -LiteralPath "$slotDir.lease.json" | ConvertFrom-Json
$tool=Join-Path $slotDir 'isolith_slot.ps1'
if (!(Test-Path $tool)) {$tool="$HOME/.codex/skills/isolith-workspace/scripts/isolith_slot.ps1"}
Set-Location $repo
$runtime=if($Control){'out/control'}else{'out/dev'}
& $tool benchmark -Slot (Split-Path $slotDir -Leaf) -Session $lease.session -Run {
    if ($Demo -ne 'Mountain') {$env:ISOLITH_COATING='1'}
    $env:ISOLITH_GRAPH_EDITOR=if ($Demo -eq 'MaterialGraph') {'1'} else {'0'}
    # Keep vegetation present while leaving the coating easy to inspect.
    if ($Demo -ne 'Mountain') {$env:ISOLITH_GRASS_DENSITY='1.5'}
    $env:ISOLITH_GEO_TEXELS='1'
    $extra=@()
    if ($Demo -eq 'Excavation') {
        $extra=@('--terrain-script',"$repo/tools/w17_excavation.json",'--show-sculpt-voxel')
    }
    if ($ExitAfterFrame -gt 0) {
        $extra+=@('--exit-after-frame',$ExitAfterFrame,'--headless-size',960,540,
                  '--headless-camera',-105.47,34.2,14,'--headless-pitch',0.5,'--headless-pivot',7)
    }
    if ($Demo -ne 'Mountain') {$extra+=@('--initial-camera',-105.47,34.2,14,.5,7)}
    & "$repo/$runtime/src/editor/LaunchMountain.cmd" @extra
    if($LASTEXITCODE) {throw "Editor exit code $LASTEXITCODE"}
}
