# Geological material evolution

The native replay executable runs the production DX12 Bake and Detail shaders without an editor, renderer, scene load, scheduler or asset lookup. The editor is needed only for a new job capture and end-to-end qualification. Use a private development checkout and paths in its registered slot. Keep builds outside the adapter lock and pause them during measurements.

## Run a new comparison

Start in an x64 MSVC developer shell with the Windows SDK, DXC, Python 3.12, NumPy and Pillow. Use the same compiler and SDK for all candidates. In this campaign the SDK was 10.0.26100.0. Set the slot and owning session from the verified lease. The paths below assume an integration checkout under that slot. Use a new directory so results cannot overwrite earlier evidence.

```powershell
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$slot='S01'
$session='w121-01a2c290' # replace when using a different verified lease
$base=(Resolve-Path ..).Path
$env:TMP=$env:TEMP="$base/tmp"
$env:PYTHONPATH="$pwd/tools"
$env:OPENBLAS_NUM_THREADS='1'
$r="$base/reports/replay-next"
New-Item -ItemType Directory $r
$dataset="$base/reports/evo"
foreach($file in 'fields.bin','p128.bin','p512.bin','p2048.bin','p8192.bin','hold.bin','blind.bin','reserve.bin','corpus.json'){
    Copy-Item "$dataset/$file" $r
}
cl /nologo /O2 /EHsc /std:c++17 tools/evolution/replay.cpp /Fo"$r/replay.obj" /Fe"$r/replay.exe" d3d12.lib dxgi.lib
python -B tools/evolution/build.py $r Ref Trial=HEAD
$env:GEO_ADAPTER='UHD Graphics 630'
./tools/isolith_slot.ps1 benchmark -Slot $slot -Session $session -Run {
    foreach($n in 128,512,2048,8192){
        ./tools/evolution/measure.ps1 -Root $r -Label "trial-$n" -Ids Ref,Trial -Dataset "p$n" -Rounds 10
    }
    $env:GEO_SAVE_RAW='1'
    try {
        ./tools/evolution/measure.ps1 -Root $r -Label validation -Ids Ref,Trial -Dataset blind -Rounds 4
    } finally { $env:GEO_SAVE_RAW=$null }
}
python -B tools/evolution/quality.py $r validation blind
```

For RTX 5070 evaluation select the adapter substring `RTX 5070` and establish a fresh paired reference on that device. The default is an Intel hardware adapter containing 630. The local measurements cover only the UHD 630. Keep SM 6.2 and `-enable-16bit-types` consistent with the production pipeline. A release build of DXC with `-Qstrip_reflect` supplies both stripped objects and compressed listings. Candidate IDs use letters, digits, hyphens and underscores. Use `ID=commit` to decouple names from local experimental branches. Ref is pinned to 53b00328c1ea5d88be350e3ba46aefcb3cd1f807. The build tool reads the shader sources from Git. New includes must be in the exported geo, common or w6 families.

Each ID owns separate source, compiled objects, DXIL listings and a build manifest. Avoid reusing IDs. The measurement wrapper verifies object hashes and removes duplicate object sets within a comparison. It expects Ref first. Use an even number of rounds and AO quality 0, 1 or 2. A standalone invocation from the evidence directory uses `replay.exe p2048 10 1 trial Ref Trial` under the same benchmark lock. Logs go to stderr and CSV to stdout.

## Capture and format

The preserved S01 data live under `reports/evo`. The original Mountain source objects and verified Wave 12.1 field volume stay in place. For new captures, use the standard private Release EditorDx12 build with the verified map and Ninja. From a clean checkout run `tools/evolution/capture.ps1 -Root $r` with a fresh root under reports. This MSVC helper reuses the matching checkout's Release objects and link libraries. It replaces only standardPasses.cpp in a private executable. It expects the Wave 12.1 Ninja layout and no spaces in private checkout paths. The injected code records jobs before upload and records the first field snapshot. Run `python -B tools/evolution/capture.py $r` under the slot lock. The route has seven sites with a final terrain subtraction and no field edits. Keep the four bound fields unchanged during capture. Stage the Wave 12.1 `fields/sites.json` and `fields/granite/Mountain.vvf` in the parent report directory using the verified inputs if capturing on another machine.

Run split.py, corpus.py, plates.py with argument prepare, then reserve.py in that order. Each takes the root as its first argument. The corpus manifest records hashes and offsets. All inputs are little-endian.

* stream.bin starts with a uint32 word count and the packed GeologySource words. Repeated uint32 frame and count pairs precede that frame's 112-byte jobs. Field bytes include the four geological controls, four supports, grid, octaves, granite selector, directory and packed samples. The shader includes own the palette and mineral CDF. The capture uses seed 7349, 20 octaves and 8× tiling.
* The batch files contain unique jobs with the destination slot compacted. The runner constructs a flat shader-compatible directory and repair list for neighbors in the batch. Missing owners follow the production fallback. The report's balanced page sets have real adjacency, not the editor's complete resident history. The visual sets include a full halo. For split candidates, the reserved field word at byte 64 carries the compact capacity and a Rock pass writes 36 scratch bytes per voxel before Bake.
* Uploads are staged once to default heaps. The shader-visible input buffers, pool and height plane stay resident throughout the timed rounds. Query intervals separate Bake, the barrier and PSO switch, and Detail. One command list contains all candidates in a round. A single fence retires the whole round. No per-dispatch CPU wait, timestamp resolve, validation or shader compilation is inside a timed interval.
* Rounds −1 and −2 validate before and after timing with distinct poison values. A saved raw file contains 1,024 packed bytes per page followed by 256 height bytes per page. The final validation recomputes the full outputs. The wrapper rejects temporal changes and malformed measurements. Quality metrics and visual review remain necessary for any differing result. The runner assumes trusted production shaders and valid captured fields. It is not a GPU memory-access validator.

## Profiling and quality

Build the probe IDs IsoVoronoi, IsoFractal, IsoFracture, IsoScree, IsoPalette, IsoHeight, IsoNormals and IsoAO through build.py. Measure alongside Ref. See stages.py for live outputs and proxy inputs. Use only the corresponding Bake or Detail time. These probes are independent and overlap. Counts, Reuse and Wave are untimed instrumentation experiments. The earlier Field, Blocks, Layer, Bands and Deposit prefix tests show critical-path growth. None are fitness candidates.

Replay the plates dataset with GEO_SAVE_RAW=1 and label plate. Run `python -B tools/evolution/plates.py $r render` for identically lit oblique sections, vertical sections and absolute difference images. The renderer uses trilinear readback values. Temporal comparisons use binary regeneration. Face errors compare adjacent samples' jump relative to the reference. For approximate promotion inspect outliers, phase, spatial frequencies, mineral and material distributions, and close visual comparisons. Individual cell IDs may change. Reject nonfinite or corrupt samples, unstable output, visible seams and loss of material differentiation.

The research report is generated by report.py from the named S01 campaign runs. Use `node tools/evolution/check.cjs` with the report directory as the working directory and an absolute script path to test its controls offline. The reports reference nearby source snapshots and data files. Keep the directory together. Paired editor routes use qualify.py with IDs X6 and P7a under the adapter lock. Each route uses the original executable, identical settings and a private shader copy. Incomplete screenshot pilots are excluded.

The lossless readback archive retains a Ref.raw per label and stores per-candidate XOR streams prefixed by a SHA-256 digest. `readbacks.py ROOT check` verifies every delta. Use restore with sufficient disk space for analysis, or pack to verify and compact restored files. overlays.py preserves the pilot UI and scene RGBA differences against the matching reference image. It supports pack and restore. The complete campaign evidence belongs to the held slot.
