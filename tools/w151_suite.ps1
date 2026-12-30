#requires -Version 7.3
# From the leased integration tree. Each phase creates fresh evidence and
# refuses to overwrite existing captures or a previously baked library.
param([Parameter(Mandatory)][ValidateSet('Control','Voxel','Demos','Pressure','Seedless','Report')][string]$Phase)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$tree=Split-Path $PSScriptRoot
Set-Location $tree
$root=Split-Path $tree
$record=Get-Content "$root.lease.json" -Raw | ConvertFrom-Json
if((git branch --show-current) -ne $record.branch){throw 'Wrong integration tree'}
$env:TMP=$env:TEMP="$root/tmp"
$env:PYTHONPATH="$root/py"
$slotTool="$HOME/.codex/skills/isolith-workspace/scripts/isolith_slot.ps1"
if($Phase -eq 'Report'){
    python -B tools/w15_verify_bakes.py
    python -B tools/w151_metrics.py ../reports
    python -B tools/w151_gallery.py ../reports
    python -B tools/w151_accept.py
    ./tools/w151_launch.ps1 -Prepare
    return
}
& $slotTool benchmark -Slot (Split-Path $root -Leaf) -Session $record.session -Run {
    switch($Phase) {
        'Control' {
            python -B tools/w151_run.py control import-visual matrix
            python -B tools/w151_run.py control meadow-lod mixed-caves-visual excavate-visual inspect-visual paint-timed reload-visual paint-visual
        }
        'Voxel' {
            python -B tools/w151_run.py voxel mixed-visual matrix legacy-full-1080
            python -B tools/w151_run.py voxel meadow-lod mixed-caves-visual excavate-visual inspect-visual paint-timed reload-visual paint-visual
        }
        'Pressure' {
            python -B tools/w151_run.py control stress-full-1080
            python -B tools/w151_run.py voxel stability stress-full-1080 stress-saturation-1080 stress-saturation-native-1080
        }
        'Demos' {
            python -B tools/w151_run.py voxel audit audit-caves
            python -B tools/w151_demo_run.py build audit tour flight excavate move
            python -B tools/w151_dripstone.py
        }
        'Seedless' {
            # Only the private derivative is set aside. No change to mapped inputs.
            $seed=Join-Path $tree 'out/dev/src/editor/Mountain.grass.f32'
            $aside=Join-Path $root ("tmp/seed-"+[guid]::NewGuid()+".f32")
            Move-Item -LiteralPath $seed -Destination $aside -ErrorAction Stop
            try {
                python -B tools/w151_demo_run.py flight --reports ../reports/seedless
            } finally {
                Move-Item -LiteralPath $aside -Destination $seed -ErrorAction Stop
            }
        }
    }
}
