# ISOLITH Wave 14.1

This checkout continues Wave 14 at `164b3e7f`. The held development build targets Native DX12 Release on Intel UHD Graphics 630. The original checkout, geometry exchange code and shared scene inputs remain available. No portable archive is required to run this build.

## Start a session

Use **LaunchMountain.cmd**, **LaunchMountainCombined.cmd**, **LaunchMountainCaves.cmd** or **LaunchCanyon.cmd** in the slot root. Close one before starting another. Each launcher checks the mapped commit, obtains the shared adapter lock and runs with private preferences. Mountain starts with procedural geology. The combined launcher adds terrain-local calibration and a surface correction to the same sample. Save a separate scene to retain changes. Existing authored stacks take precedence over sample initialization.

* [Interaction and controls](w141-interaction.md) covers the four outliners, dual brush state, capture, camera navigation, spline points and isolation.
* [Hybrid terrain](architecture/hybrid-modeling.md) covers procedural ordering, sculpt destinations, merges, chunk inspection and contact publication.
* [Feedback and residency](w141-residency.md) describes the DX12 resize audit, stale request handling, CoverageFirst scheduling and test criteria.
* In the slot, open `reports/gallery/index.html` for the split comparison, cost tables, full captures and Wave 14 versus embedded and detached material previews.

## Authoring controls

**S, W, E and R** choose the global tool. **B and P** independently toggle sculpt and paint. Both outlines can be visible. The most recently activated brush writes the next stroke. A captured gesture keeps its original target. The two transaction owners are separate, so there is no simultaneous two-journal write. Use **K** for spline points and **Shift+P** for Placer. Right drag takes navigation input. Click an inspected row again or click empty outliner space to clear it. A shared mask with ambiguous assignments requires a specific layer choice.

**Sculpt Layers** defaults to baking into the main voxel layer. Choose **Bake into** to target another editable voxel layer. Select the corresponding world objects to bake. **Merge down** and **Merge selected…** operate on compatible masked layers. Use **Chunk representations** in the viewport to check storage. Green marks height tiles, blue voxel sources, gold safe conversion candidates, red protected regions and cyan conversion in the current stroke.

**Terrain Layers** exposes **Normalize geological weights**. Keep it enabled to preserve the proportions of unlocked competitors when a geological contribution increases. **Lock weight** reserves the existing assignment. The editor also honors the field lock. For multiple grids or opposite inversions of the same channel, automatic normalization refuses the stroke. Disable it for independent edits. A shared channel is still a single value wherever it is referenced.

**Palette matching** uses the imported surface colormap. Choose **Mean color matching** or **Color distribution matching**, then **Calculate**. **Preview** compares source and candidate rock swatches. **Apply calibration** publishes the result to this terrain. **Reset** clears local transforms. **Bake into copies** duplicates calibrated assets in the scene and rebinds the assignments. Original assets keep their palettes. Recalculate after mask edits. Calculation is an explicit synchronous action.

**+ Colorization layer** defaults to the current color field when compatible. Choose **Source colormap** to use the imported surface. Set depth and edge falloff for that source. For local paint choose a Color or Colormap field and **Paint color**. Replace writes straight RGB with independent coverage. Erase reduces coverage to reveal earlier contributions. Each row has an optional scalar mask, channel, inversion, opacity and material inclusion or exclusion. Reorder with **Up** and **Down**.

| Blend | Effect |
| --- | --- |
| Multiply | Tints the current albedo by the source RGB |
| Overlay | Applies contrast relative to the geological color |
| Transfer color | Transfers chroma while keeping the incoming luminance before gamut clipping |
| Replace | Mixes directly toward the source, including its luminance |
| Low-frequency match | Scales local variation by the residual between the filtered target and the current calibrated mixture |

Adjust **Color strength** and **Luminance** separately where applicable. Use Low-frequency match for the combined workflow. At full opacity a full-strength Replace can intentionally obscure mineral colors. All modes preserve the height, normal and occlusion channels.

**+ Distribution layer** creates a Grass assignment. Choose **Grass (built-in)**, set density and optionally assign a mask channel. Without a mask it uses Mountain suitability. Toggle the row to disable its contribution. The existing generator uses the Mountain surface, height seed and terrain tint refinement. The two migrated Mountain scenes receive a live Grass row and an initially disabled surface color row. This generator still requires its original terrain inputs. An arbitrary scene without the surface data cannot generate grass from a standalone mask alone.

In the procedural material editor, **Detach preview** opens the same camera and image in a dockable panel. **Embed preview** returns it. The panel scales one rendered texture to available space. The GPU texture resolution stays fixed. Under **Gravel and sand**, toggle coarse gravel, fine gravel or sand and grains independently. **Clusters** under **Voronoi and rock** now reaches 10. Apply material parameter changes to publish them.

## Data flow and limits

### Editing and collision

The selection service holds transient primary inspection state. The Brush Manager retains the two brush targets and arbitrates pointer ownership. Shared sampling and adjustment keep a world-space anchor during radius changes. A full spherical dab applies on a visible surface or exposed section. Spline capture continues through successive frames, including a cancel on focus loss.

For each changed cell the field painter reserves locked mass, clamps the target to remaining capacity and distributes the remaining room proportionally across competing geological channels and the implicit default. A decrease releases weight to the default. Colorization, distribution rows and unrelated fields contribute no mass. The field library stages and flushes backing writes before publishing any member of a batch. One history entry owns the before and after images for every affected field across the stroke. The limit is 8,192 field pages per stroke. Smoothing samples one pre-dab image across page seams.

Disjoint roots can bake independently. A regional bake with remaining operations compares the staged result against the complete expression at multiple levels. A fine-level match alone is insufficient because filtering a composed cutter can change a coarse sample. A failing split leaves the journal untouched. Explicit baking still waits for the private sampler. Merges preserve masked air as well as solid samples. Incompatible, locked and intervening overlapping contributors are protected.

The contact runtime cooks from detached snapshots with a 33³ halo and revision tokens. Obsolete work cannot replace a newer installed collider. Unchanged portions of a retained page remain usable during a local cook. The travel guard stays active near new solids and missing coverage. Height conversion scans the vertical column and conservatively accepts a union height base with one compatible unlocked voxel overlay. Complex compositions, caves, overhangs and uncertain columns stay protected. The diagnostic samples an 11 × 11 neighborhood around the brush or pivot.

### Material evaluation

The imported VVC surface supplies linear RGB, support and original height. Calibration accumulates masked, coverage-weighted moments at sampled surface positions, including unassigned default mass. A deterministic odd stride samples roughly 32K positions on large inputs. At least 32 weighted samples are required per assignment. Mean matching offsets the palette. Distribution matching also scales each channel by the ratio of standard deviations, clamped to 0.25–4. This approximation uses equal mass across mineral families and the existing discrete probabilities within each family. Gamut clipping can compress contrast. It does not estimate cross-channel covariance.

Assignment-local gains and biases compile into the shared GPU color table. The discrete mineral intervals and P14b and P7a selection algorithms remain intact. Static colorization runs in virtual page generation before lighting. The low-frequency path uses five spatial taps and a bounded ratio relative to the calibrated mixture. The source fades with vertical distance from the original surface, four metres in the sample. Volumetric RGB uses coverage-weighted interpolation. Neither path adds a deferred full-screen color lookup.

The stack supports eight active geological assignments and eight color rows. A surface cache stores one height and one packed color per XZ column, up to 8,388,608 columns and 16,384 per axis. Unsupported maps skip the surface layer. Sparse edits invalidate the union of sampling footprints, including low-frequency neighbors when several rows share a field. Global layer parameter changes can invalidate the entire material stack. Scene replacement and missed field revisions rebuild the snapshot. Material edits do not recook terrain geometry.


## Focused qualification

Evidence paths below are relative to the held slot's `reports` folder. Each device run used the shared adapter lock with compilation paused. The measurements describe single replays at different stages of integration. Raw CSVs and logs stay with their respective runs.

### Host and interaction checks

The Release suites passed 524 NativeVoxelTests, 42 EditorShortcutTests, 28 TerrainPhysicsTests and 9 TerrainEditingTests. Their text reports carry the suite names. They include slope, cave, roof, mixed boundary, field lock, normalization, interpolation, palette and revision checks. The 264-frame `finalGestures/brush` replay checked brush state, a stationary adjustment center, camera routing and section state. `inputFinal/visualization.json` confirms that deselection and visualization changes followed by a Lit stroke changed the selected mask revision from 1 to 2. A prior run had captured a valid stroke between sample centers without touching a cell. The interactive minimum now includes the nearest centers even at a corner.

### Resize, contact and modeling

* `resize2/resize.json` records 125 frames with DRED and the debug layer. Six sweeps exercised 1279×719, 1281×721, 1365×767, 1919×1079 and 1921×1081. The replay covered 17 dock extents, 12 window sizes, minimize, restore and six edits. No invalid IDs, feedback overflows or removal occurred. Median GPU time was 23.15 ms and p95 was 63.24 ms for 73 steady samples. The clipped-tile sampling error and stale observation lifetime were identified and corrected. The original Intel device removal was not reproduced. Its cause remains unknown. Actual target changes can still wait for the queue.
* `contact141/summary.json` and `contact141b/summary.json` distinguish an unavailable-coverage guard from a physical hit. Ten transforms during 21 measured frames originally guarded 12 frames with zero actual hits. Bounding the hazard to the changed part of retained pages reduced that count to zero and increased travel from 0.9 to 2.1 m. Selection alone triggered zero model changes. The first run included synchronous captures, so its frame peaks are unsuitable as a timing baseline.
* The capture-free run recorded median frame times of 22.875 ms in flight, 23.514 ms while selected and 26.469 ms during transforms. Transform peaks were 30.655 ms per frame, 5.167 ms contact CPU, 4.329 ms source sync and 0.0061 ms publication-lock wait. Worker fence waits reached 24.251 ms off the render path. Seven obsolete jobs were cancelled.
* `density2.txt` records exact hybrid sphere, overlap, motion, cutter and restore probes. A deliberately unsafe cutter split differed at L1 and was rejected without modifying the journal. A same-page disjoint bake followed by a paired Mesh Solid and cutter preserved all 32,768 density samples and 370,852 OBJ bytes through bake, merge, history and reload. The debug layer reported no errors.
* `gizmos/spline/engine.log` records placement, manipulation, undo, redo, loop, reverse, delete and 21 passing gizmo trials. A scripted run cannot cover every OS focus and docking sequence.

### Edit recovery

`coverage2/coverage.json` compares the prior scheduler with the revised scheduler in the same binary. A result requires three consecutive qualifying frames. Timings include telemetry latency. Direct support and fine demand can recover separately. Both runs reported zero peak uncovered pixels.

| Time after edit | Prior policy | CoverageFirst |
| --- | ---: | ---: |
| Material coverage | 0 ms | 0 ms |
| Visible coarse support | 268.8 ms | 107.1 ms |
| Visible material detail | 610.6 ms | 628.3 ms |
| All queued material repairs | 693.7 ms | 713.4 ms |
| Sculpt coverage and detail | 150.6 ms | 145.9 ms |
| CSG coverage | 59.8 ms | 0 ms |
| CSG detail | 59.8 ms | 53.2 ms |

Visible material support returned sooner while fine detail took one extra frame. The revised run also accumulated 6.01 million fallback pixel-frames versus 5.80 million. Four sculpt jobs and thirteen CSG changes exercised mixed LODs. CSG dirty owner-frames fell from 88 to 21. Temporary clean parents can hide features finer than their spacing.

### Mountain color study

The five variants in `gallery/index.html` share poses, lighting, excavation and section at 1024×576. Source means full-strength Replace from the original converted VVC under the same lighting and finite support. It is a rendered reference. The first three views measure camera generation. A final eight-metre mask edit supplies the invalidation window. Memory is the extra allocated field upload capacity summed across two frames, excluding driver overhead. P14b supplied the gallery. A separate P7a launch with spatial correction and grass completed 75 frames.

| Treatment | GPU µs per page | Median generation ms per frame | Extra MiB | Edit invalidation ms | Edit GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Source | 4.566 | 2.460 | 16.125 | 0.621 | 81.45 |
| Geology | 4.631 | 2.368 | 0 | 0.557 | 81.59 |
| Palette | 3.986 | 2.245 | 0.125 | 0.517 | 41.43 |
| Colorization | 4.624 | 2.549 | 16.125 | 0.579 | 83.87 |
| Combined | 4.572 | 2.561 | 16.125 | 0.554 | 80.14 |

Generation and edit job counts vary. The table cannot establish a speedup. Five assignments including the default were calibrated. The eye-height error in frame-average RGB against the reference fell from 0.1321 for geology to 0.0166 for calibration, 0.0744 for colorization and 0.0127 combined. This metric uses approximate linearized shaded frames and includes the background. The combined cross section remained dark, with error 0.0628 versus 0.0323 for colorization alone. For cuts that should expose natural rock, keep depth finite and compare the two workflows independently.

`paintFinal/summary.json` records the central crop's mean red minus green in capture code values. It measured 13.05 before painting, 91.28 after Replace, 13.05 after Erase and 91.13 after Undo. The erase submitted 30,961 page jobs with 0.599 ms accumulated invalidation and 146.6 ms GPU edit work across the observation window.

### Reproducing the build

Use PowerShell 7.3 or later and the repository slot workflow. Set TMP and TEMP inside the lease. Configure a new checkout with the verified icon and pinned source dependencies per the repository ISOLITH skill. For a configured integration worktree, refresh the asset map after any commit and regenerate the Mountain mapping before launching.

```powershell
py -3.12 -B tools/isolith_dev.py
py -3.12 -B tools/w11_mountain.py
./tools/isolith_build.ps1 -Targets EditorApp,TerrainEditingTests,EditorShortcutTests,TerrainPhysicsTests,NativeDensityTest,NativeVoxelTests -Jobs 5
./tools/w141_launch.ps1 -CreateLaunchers
./tools/w141_launch.ps1 -Scene Mountain -Color combined -Verify
```

The launch script obtains its own lock. Run other GPU tools inside `isolith_slot.ps1 benchmark` with the active slot and session. Use fresh slot-local report directories for `w141_resize.py --debug`, `w141_contact.py`, `w141_coverage.py`, `w141_gallery.py`, `w141_color_stroke.py`, `w141_inspection.py --splines`, `w131_field_input.py` and `w13_brush.py` with its brush case. Run `NativeDensityTest.exe --hybrid-only` from the directory containing its private shaders. The private Python environment supplies NumPy, Pillow and pyspng. No CUDA runtime or cross-backend visual qualification was performed in this wave.
