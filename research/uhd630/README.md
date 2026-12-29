# UHD 630 checkpoint and RTX 5070 continuation

The [interactive report](evo/index.html) opens locally. [Registry](evo/registry.json) records the frozen control and 48 variants. Seven generations are complete. P7a is approved, X6 is the exact alternative and P14b is the aggressive comparison. Preserve the UHD 630 evidence as read-only and use separate results for generation 8. The archive merges retain the original commit graph with P7a as the working source tree. Consult the registry for genetic parents and full commit IDs. Local branch names in checksums.json are historical, including the P14 branch that advanced to P14b.

## Fresh checkout

Use PowerShell 7.3+, x64 MSVC developer environment, Windows SDK (originally 10.0.26100.0), DXC on PATH, Python 3.12 with NumPy and Pillow. Use full Git history. The standalone benchmark needs no editor assets. From a new directory run

```powershell
$env:GIT_LFS_SKIP_SMUDGE='1'
git clone --single-branch -b research/geology-evolution-uhd630 https://github.com/fxslava/VoxelEngine.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location VoxelEngine
python -B research/uhd630/check.py
./tools/isolith_slot.ps1 status
```

Choose a free slot and unique session and integration branch per AGENTS.md. Keep the assigned slot for measurements. Example for a new session

```powershell
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$session='rtx-'+[guid]::NewGuid().ToString('N').Substring(0,8)
$base=./tools/isolith_slot.ps1 acquire -Session $session -Branch "research/$session" -Base (git rev-parse HEAD)
$slot=Split-Path $base -Leaf
./tools/isolith_slot.ps1 checkout -Slot $slot -Session $session
Set-Location "$base/integration"
$env:TMP=$env:TEMP=(New-Item -ItemType Directory "$base/tmp" -Force).FullName
$env:PYTHONPATH="$pwd/tools"
$env:OPENBLAS_NUM_THREADS='1'
$dataset="$pwd/research/uhd630/evo"
$r=(New-Item -ItemType Directory "$base/reports/rtx5070").FullName
Copy-Item "$dataset/*.bin","$dataset/corpus.json","$dataset/manifest.json","$dataset/sites.json","$dataset/plates.json","$dataset/reserve.json" $r
$registry=Get-Content "$dataset/registry.json" -Raw | ConvertFrom-Json
$ids=@('Ref','P7a','X6','P14b')
$specs=foreach($id in $ids){ "$id="+($registry | Where-Object id -eq $id).commit }
cl /nologo /O2 /EHsc /std:c++17 tools/evolution/replay.cpp /Fo"$r/replay.obj" /Fe"$r/replay.exe" d3d12.lib dxgi.lib
python -B tools/evolution/build.py $r @specs
$env:GEO_ADAPTER='RTX 5070'
./tools/isolith_slot.ps1 benchmark -Slot $slot -Session $session -Run {
    foreach($n in 128,512,2048,8192){
        ./tools/evolution/measure.ps1 -Root $r -Label "rtx-$n" -Ids $ids -Dataset "p$n" -Rounds 10
    }
    $env:GEO_SAVE_RAW='1'
    try {
        ./tools/evolution/measure.ps1 -Root $r -Label rtxqa -Ids $ids -Dataset train -Rounds 4
    } finally { $env:GEO_SAVE_RAW=$null }
}
python -B tools/evolution/quality.py $r rtxqa train
```

Confirm the adapter name in the device logs. Record driver and compiler versions. Compare against Ref on the same GPU. To rebuild all candidates set $ids to $registry.id before compilation in an empty run directory. Keep Ref first. Use fresh IDs with explicit ID=commit for mutations. Reserve hold, blind and reserve for qualification. Keep the 20% exact and 80% approximate split, inspect quality outliers and review plates before selection. See [benchmark instructions](../../tools/evolution/README.md) for profiling and visual review.

The standalone inputs include the raw capture, packed fields, batches and plate halos. The adjacent fields directory preserves the geological volume and sites for recapture. Original machine paths in logs and editor maps are provenance only. Rebuild executables and resolve assets on the new machine for editor work. The portable check.py verifies archived file hashes, historical editor receipts, source ancestry and XOR readbacks. The original verify.py also expects the local qualification executable. No Windows runtime or editor executable is distributed here.

