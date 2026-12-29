# Wave 12.1 · Geological field integration

## What the camera was seeing

The accepted Wave 12 seed is spatially varied. Reclassification from the two verified source objects agreed exactly at 262,144 surface columns. The old device's weight view shows material support, including at the matched site (119.140625, 22.99688, −521.484375) m. Its lit view shows a nearly continuous slab. On the integrated device the centre pixel resolves to 117, 0, 14, 124 and 0 parts in 255 of bedrock, granite, talus, sand and gravel. The same formation now exposes a particulate surface.

The old generator added 0.17 × (1 − L − L²) to the rock's comparison height for the granite recipe where L is combined loose support. That bias is positive below 0.618. This is the sign change of one term, not an absolute cutoff. At the example site the old bias was +0.02821. Intact rock often beat every sediment band. All three loose presets share Rock 07's component-zero CDF. This explains why different weights could shade like the same rock.

Only 70,377 of 156,771 nonzero loose column centres exceed 0.618. At the 3.90625 m material root, two trilinear filters and 8-bit storage change the distribution. The independent model finds 47,226 above that level, 184,877 nonzero. Mean residual rises from 57.65% to 60.58%. These counts measure exposure to the old bias. They do not predict the final cell winner.

## Registration and dependencies

1. The [classifier](../tools/w12_mountain.py) uses verified 8193² elevation and RGB16 inputs. It averages 16² linearized RGB taps per 3.90625 m column. Height, slope, lowland, chroma and local variation cues determine ridge, scree, sand and rounded-gravel support. The original signed vertical shell covers the two interpolation taps around the height extrema. These geographic modifiers remain baked into the volume. There is no view-dependent reclassification during edits.
2. VVF1 stores four Wave 11 scalar fields, with origin (−1000, −50, −1000) m. The [binding code](../src/core/geologyFields.h) selects the first visible matching ID by description tag, grid, scalar role, zero fallback and linear filter. The sandstone tag intentionally binds the ridge that uses granite by default. Display labels can change. No fifth field is allocated.
3. [Scene loading](../src/editor/editorScene.cpp) imports a validated four-field seed only for mapped Mountain or MountainCaves inputs with no saved volume. The private launchers check for the seed and asset map. An explicit snapshot owns its fields, even if they have been deleted. Opening an unseeded original without the launcher environment can legitimately show residual rock. The production distribution selector must be set to Bound fields.
4. [GeologySource](../src/material/geologySource.h) reads each bound page synchronously. A failed read aborts generation. Channel zero from each scalar becomes one UNORM8 byte in ridge, talus, sand, gravel order. Hash keys are signed XYZ. The cell address within a 4³ field page is X + 4Z + 16Y. This differs deliberately from the X + 4Y + 16Z order in the 4³ material page. Edits rewrite only the relevant channel, advance the upload generation and withdraw material owners over the spatial change plus filtering, cell-anchor and AO support. Binding and layout changes rebuild. Every retired ring gets the current snapshot before its first dependent job. This path has no asynchronous field miss. An absent key means no authored support. An unready material footprint gets a complete parent or an explicit unresolved state, magenta in the new views.
5. The [bake](../src/shaders/geoBake.hlsl) binds the job, snapshot, pool and height indices at b0, with lighting parameters at b3. Job LOD is the physical code minus four. Thus job.step × 2^(key.lod+4) / 16 equals the lookup pitch. The origin plus the signed integer sample coordinate times this pitch gives world metres. Field coordinates subtract the field origin, divide by the field pitch and subtract half a cell. Interpolation precedes support multipliers and division by max(1, sum). Bedrock receives the residual. Only procedural coordinates multiply by tiling. The cell's stable anchor is divided by tiling before its own field lookup. Different cell sizes can place anchors at different world locations. The same world point keeps the same masks.
6. [geoControls](../src/shaders/geoGenerator.hlsli) computes the continuous controls once before the expensive traversals. Loose weight drives erosion and medium stones, talus plus gravel drives the coarse band, sand plus gravel affects rounded caps and gaps, sand raises the infill level, and the ridge modulates granite foliation or sandstone bedding. Talus contacts modify overlap and the probability and depth of cracks. The comparison offset is −0.17L. Relief fades from intact rock with deposit support. Pure endpoints, octave count, normals, AO, amplitude controls and accepted color tables are preserved. No per-material full generators are evaluated.
7. A single cell hash variate selects the weighted material interval and then a conditional [mineral CDF](../src/shaders/geoPalette.hlsli). Stable site weights select discrete identities. The sample outside authored support falls back to rock. Height is cached in FP32, gradients and AO reuse adjacent samples. Material removal and geometry cuts expose the same world-space volume. Deep excavation beyond the shell can legitimately reveal bedrock.

## UHD 630 findings

The 1280 × 720 DX12 Release runs kept 8× tiling, 4³ chunks, 20 octaves and automatic density. The reported intervals include profiling and coverage inspection. Each case ran once. Times end at the first frame that stayed fully exact through the stationary window.

| Pool and density | Wave 12 at 2,048 | Integrated fixed grant | Elapsed result |
| --- | --- | --- | --- |
| 256 MiB at 0.5 | 77 frames in 4.66 s | 2,048 | 64 frames in 4.37 s |
| 512 MiB at 1.0 | 156 frames in 11.26 s | 4,096 | 90 frames in 8.28 s |

Turning retention off restored the original 77 and 156 frame counts. After geometry settled, rebuilding across 92 fixed frames touched 62,194 owners at half density and 231,327 at full density. The full-density peak for a single frame was only 173,937 keys. The 209,664 slots in 256 MiB cannot retain that full cycle. The 512 MiB pool can. With full density and 512 MiB, unrestricted generation reached stable coverage at frame 61 but took 14.59 s. Moving grants of 1,024 and 2,048 lowered P95 from 49.44 to 40.31 ms and 74.17 to 55.61 ms respectively. Exact pixel shares in motion fell from 80.76% to 68.79% and 67.45% to 64.80%. All four motion windows had zero holes.

The field replay saved the live painted library to VVF1 and imported it in a second editor on the original terrain. Undo and redo changed the centre of the image with identical outer strips. The granite mask at 1× and 8× matched exactly. A subtraction exposed the same edited volume. The 128 MiB excursion evicted 210,745 pages and generated 76,036 on return. A separate attempt at a standalone terrain snapshot exhausted the drive during the terrain write. The field replay does not validate that whole-scene operation.

## Review and reproduction

Use the [throughput audit](w121-material-throughput.md) for scheduling and [field calibration](w12-geology-fields.md) for the original seed. The new inspector offers Effective mixture, Dominant material, five grayscale weight views and Palette code. IDs 29–36 replay the same atlas the lighting pass resolves. Red, blue, yellow, green and slate denote granite, talus, sand, gravel and bedrock respectively. In raw palette mode the nearest resident tap gives red code 3 + 6 × ID with green and blue both 255.

From a verified leased integration checkout, use PowerShell 7.3+, private TMP and TEMP, and Python 3.12 with NumPy, Pillow and pyspng. Resolve the 48 inputs with tools/isolith_dev.py. Build EditorApp with tools/isolith_build.ps1 and pinned read-only dependency sources. Keep compilation separate from device work. For a fresh report directory set $r, $slot and $session to the matching paths and lease. Place the verified Wave 12 granite seed at $r/fields/granite/Mountain.vvf. Keep all evidence from the original build separate from subsequent runs.

```powershell
py -3.12 -B tools/w121_fields.py "$r/fields/granite/Mountain.vvf" "$r/fields"
# Run before and legacy with the unmodified 0d4824d executable and shaders.
./tools/isolith_slot.ps1 benchmark -Slot $slot -Session $session -Run {
    py -3.12 -B tools/w121_replay.py $r before legacy
    if ($LASTEXITCODE) {throw 'Control replay failed'}
}
# After deploying the integrated build and resolving its map.
./tools/isolith_slot.ps1 benchmark -Slot $slot -Session $session -Run {
    py -3.12 -B tools/w121_replay.py $r views sweep
    if ($LASTEXITCODE) {throw 'Matrix failed'}
    py -3.12 -B tools/w121_edit.py $r
    if ($LASTEXITCODE) {throw 'Edit replay failed'}
    py -3.12 -B tools/w121_controls.py $r
    if ($LASTEXITCODE) {throw 'Controls failed'}
}
py -3.12 -B tools/w121_samples.py "$r/views" -o "$r/samples.json"
py -3.12 -B tools/w121_metrics.py $r
py -3.12 -B tools/w121_launchers.py
py -3.12 -B tools/w121_report.py $r
```

A fresh replay needs a separate directory. Completed runs are reused for restart. The 512 and 1,024 high-density cases use the absolute event stream to retain events beyond the 384-frame profiler window. Preserve all snapshots with their layers. The gallery and links work locally without a service.
