#requires -Version 7.3
[CmdletBinding()]
param([string[]]$Cases,[string]$Launch,[switch]$Prepare,[switch]$Check,[switch]$Botany,[switch]$Review)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$tree=Split-Path $PSScriptRoot
$leaseRoot=Split-Path $tree
Set-Location $tree
$lease=Get-Content "$leaseRoot.lease.json" -Raw | ConvertFrom-Json
if((git branch --show-current) -ne $lease.branch -or $lease.owner -ne $env:USERNAME){throw 'Mismatched lease'}
$identity=@{Slot=(Split-Path $leaseRoot -Leaf);Session=$lease.session}
$slotScript="$leaseRoot/isolith_slot.ps1"
if(!(Test-Path $slotScript)){$slotScript="$HOME/.codex/skills/isolith-workspace/scripts/isolith_slot.ps1"}
$env:TMP=$env:TEMP="$leaseRoot/tmp"
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH="$leaseRoot/py;$tree/tools"
$variants=[ordered]@{
    Mountain='production'; MountainCaves='caves'; DistributionPainting='author'; EnvironmentalLighting='day'
    Day='day'; Night='night'; VegetationShading='combined'; BillboardInspector='inspect'
    DistantTransition='flight'; HighAltitude='high'; HighAltitudeFlight='angle'; ProceduralPlayground='handles'
    Control151='mountain-base'; Meadow='dense'; Sparse='sparse'; MixedClusters='mixed'; RockyHillside='rocky'
    ForestFloor='forest'; CaveFloor='cave'; CaveEntrance='entrance'; Walls='wall'; Stalactites='ceiling'
    MeadowTransition='return-auto'; MeadowHorizon='hills-auto'; MaterialOnly='solo'; GeometryOnly='geometry'; MatchedMountain='mountain'
}
if($Prepare) {
    $pwsh=(Get-Process -Id $PID).Path
    foreach($label in $variants.Keys){
        $cmd=@('@echo off','setlocal','cd /d "%~dp0integration"',
            ('"'+$pwsh+'" -NoLogo -NoProfile -File tools\w152.ps1 -Launch '+$label),
            'if errorlevel 1 pause')
        Set-Content -Path "$leaseRoot/Launch$label.cmd" -Value $cmd -Encoding ascii
    }
}
if($Review) {
    python -B tools/w152_stats.py
    foreach($name in 'vertical','raking'){
        if(Test-Path "../reports/$name-auto-visual/surveyx0.json"){python -B tools/w152_matrix.py "$name-auto"}
        else {python -B tools/w152_matrix.py "$name-revised"}
    }
    python -B tools/w152_performance.py
    if(Test-Path ../reports/texture-reference-visual/run.json){ python -B tools/w152_granularity.py --strict }
    if(Test-Path ../reports/speed-F-timed/run.json){ python -B tools/w152_crossover.py }
    if(Test-Path ../reports/speed-G-visual/run.json){ python -B tools/w152_projection.py }
    if(Test-Path ../reports/speed-F-load-timed/run.json){ python -B tools/w152_throughput.py }
    python -B tools/w152_gallery.py
    python -B tools/w152_tables.py
    python -B tools/w152_audit.py
}
if($Check) {
    & $slotScript build @identity -Run {
        $sources='D:/Projects/DX12Project/out/build/release/_deps'
        ./tools/w151_check.ps1 -Sources $sources
        cl.exe /nologo /std:c++17 /EHsc /Isrc tests/w152_footprint.cpp /Foout/dev/w152_footprint.obj /Feout/dev/w152_footprint.exe
        ./out/dev/w152_footprint.exe
        python -B tools/test_w152_foliage.py
        python -B tools/w152_grain.py
        if(Test-Path ../tiles/manifest.json) {
            cl.exe /nologo /std:c++17 /EHsc /Isrc tests/w152_tile.cpp /Foout/dev/w152_tile.obj /Feout/dev/w152_tile.exe
            ./out/dev/w152_tile.exe ../tiles
        }
        if(Test-Path ../clusters-stats) {
            python -B tools/w152_verify_footprints.py ../Wave15Vegetation/library ../clusters-stats --require-stats
            python -B tools/w152_verify_footprints.py ../Wave15Vegetation/library ../individual-stats --require-stats
        }
        python -B tools/w152_verify_footprints.py ../Wave15Vegetation/library ../clusters
        python -B tools/w152_verify_footprints.py ../Wave15Vegetation/library ../individual
    }
}
if($Check -or $Cases -or $Launch -or $Botany){
    & $slotScript benchmark @identity -Run {
        if($Check) {
            foreach($suite in 'TerrainEditingTests','EditorShortcutTests','NativeVoxelTests'){
                & "./out/dev/$suite.exe"
            }
        }
        if($Botany) {
            $blender=(Get-ChildItem "$env:ProgramFiles/Blender Foundation/*/blender.exe" | Sort-Object FullName -Descending | Select-Object -First 1).FullName
            & $blender --background --factory-startup --python-exit-code 1 --python tools/w152_cluster.py -- $leaseRoot
        }
        if($Cases) { python -B tools/w152_batch.py @Cases }
        if($Launch) {
            if(!$variants.Contains($Launch)){throw "Unknown view $Launch"}
            python -B -c 'from w152_run import run; import sys; run(sys.argv[1],True)' $variants[$Launch]
        }
    }
}
