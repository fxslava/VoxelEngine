# Use a fresh sparse lease at the committed research revision.
# Start from integration, pass a fresh slot-local output directory.
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Slot,
      [Parameter(Mandatory)][string]$Session,
      [Parameter(Mandatory)][string]$RunDirectory,
      [Parameter(Mandatory)][string]$Sources,
      [ValidateSet('Build','Matrix','Editor','Matched','Analyze')][string]$Phase)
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
$dataset=(Resolve-Path research/uhd630/evo).Path
$env:TMP=$env:TEMP=(New-Item -ItemType Directory -Force "$root/tmp").FullName
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONPATH="$pwd/tools"
$env:GEO_ADAPTER='RTX 5070'
$registry=Get-Content "$dataset/registry.json" -Raw | ConvertFrom-Json
if($Phase -eq 'Build'){
    python -B research/uhd630/check.py
    python -B "$skill/scripts/isolith_dev.py"
    New-Item -ItemType Directory $r | Out-Null
    Copy-Item "$dataset/*.bin","$dataset/corpus.json","$dataset/manifest.json","$dataset/sites.json","$dataset/plates.json","$dataset/reserve.json" $r
    $specs=foreach($entry in $registry){"$($entry.id)=$($entry.commit)"}
    & $slotTool build @id -Run {
        $inputs=Get-Content out/dev/src/editor/inputs.json -Raw | ConvertFrom-Json
        ./tools/isolith_build.ps1 -Icon $inputs.assets.'assets/branding/ISOLITH.ico'.source -Sources $Sources -Jobs 9
        cl /nologo /O2 /DNDEBUG /EHsc /std:c++17 tools/evolution/replay.cpp /Fo"$r/replay.obj" /Fe"$r/replay.exe" d3d12.lib dxgi.lib
        python -B tools/evolution/build.py $r @specs Wave Counts Reuse
        & "$dst/hardware/build.ps1" -Output "$r/hw"
    }
} elseif($Phase -eq 'Matrix'){
    & $slotTool benchmark @id -Run {
        & "$dst/measure.ps1" -Root $r
        $env:GEO_PAIR_SEED='507123'; $env:GEO_SAVE_RAW='1'
        try {foreach($case in 'hold','blind','reserve','p2048','p8192','plates'){
        ./tools/evolution/measure.ps1 -Root $r -Label "extra$case" -Dataset $case -Ids Ref,X4,P16,P12,P14,P7a,P14b,X6 -Rounds 4 > "$r/extra$case.log"
        }} finally {$env:GEO_SAVE_RAW=$null;$env:GEO_PAIR_SEED=$null}
    }
} elseif($Phase -eq 'Editor'){
    & $slotTool benchmark @id -Run {
        python -B "$dst/editor.py" $r Ref X6 P7a X4 P16 P14b
        python -B "$dst/editor.py" $r Ref X6 P7a X4 P16 P14b --shots
    }
} elseif($Phase -eq 'Matched'){
    & $slotTool benchmark @id -Run {
        $env:GEO_SAVE_RAW='1'
        try {
            foreach($n in 512,2048){
                $env:GEO_PAIR_SEED=[string](508000+$n)
                ./tools/evolution/measure.ps1 -Root $r -Label "matched$n" -Dataset "p$n" -Ids $registry.id -Rounds 4 -KeepIdentical
            }
        } finally {$env:GEO_SAVE_RAW=$null;$env:GEO_PAIR_SEED=$null}
    }
} elseif($Phase -eq 'Analyze'){
    & "$dst/measure.ps1" -Root $r -Phase Analyze
    python -B "$dst/provenance.py" $r > "$r/provenance.json"
    foreach($n in 512,2048){
        python -B tools/evolution/quality.py $r "matched$n" "p$n"
    }
    Copy-Item "$r/rtx*.csv","$r/rtx*.device","$r/rtx*-quality.json","$r/wave.json","$r/matched*.csv","$r/matched*.device","$r/matched*-quality.json" $dst
    foreach($case in 'hold','blind','reserve','p2048','p8192'){python -B tools/evolution/quality.py $r "extra$case" $case}
    $plates="$r/sections"
    New-Item -ItemType Directory $plates | Out-Null
    Copy-Item "$r/plates.json","$r/plates.bin" $plates
    foreach($raw in (Get-ChildItem "$r/extraplates-*.raw")){Copy-Item -LiteralPath $raw.FullName "$plates/$($raw.Name.Replace('extraplates-','plate-'))"}
    python -B tools/evolution/plates.py $plates render
    Copy-Item "$r/extra*.csv","$r/extra*.device","$r/extra*-quality.json","$r/provenance.json" $dst
    Copy-Item "$plates/plate*.png","$plates/plate-render.json" $dst
    python -B "$dst/comparison.py"
    python -B "$dst/driver.py" > "$dst/driver.json"
    python -B "$dst/finish.py" $r
    python -B "$dst/summary.py"
    python -B "$dst/report.py"
    node "$dst/check_report.cjs"
}
