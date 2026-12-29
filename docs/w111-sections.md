# Interactive sections and spherical strokes

> For current panel names, controls and docking, see [Wave 11.2 workspace](w112-workspace.md). The instructions below document the earlier version.

## Inspect a cut

Use **Window → Voxel Masks → Cross-section**. The first activation chooses the axis closest to the viewing direction. An explicit X, Y or Z choice overrides that automatic orientation. The plane starts at the camera focus, clamped to 2–24 metres. Positive retains coordinates greater than or equal to the offset. Negative retains the opposite half. Recenter to camera places the section again and retains the far half.

Fly with the usual camera controls. The section stays at its world coordinate. The cyan double arrow follows the center-ray intersection while idle. Drag either way to translate. White indicates hover and amber indicates a captured drag. The label shows the coordinate in metres. Escape returns to the starting offset. The handle uses a vertical depth slider when viewed along its axis and a screen proxy marked **off ray** for parallel or behind-camera intersections. Use **Offset** for precise positioning.

For the Mountain study use `tools/LaunchMountainFields.cmd` inside the assigned adapter lock. The study has an authored Z cut at 19.53 m. Try **Mountain / formations** and **Mountain / mineral weight**. On MountainCaves, use `tools/LaunchCaveSection.cmd` and try a Z section at -326 m through the opening from the camera at (468, 32, −349) with pitch 0.8. The cut works even before a field is selected. **Field only** reveals values throughout the plane, including air. **Isolate** controls how multiple fields blend. Disable Cross-section to restore the full terrain.

## Paint inside the terrain

Choose **Paint field**. Drag away from the handle to paint. **Show 3D brush extent** draws additional great circles around the brush. The section controls only the brush center. Moving the section after a stroke reveals progressively smaller slices through it. The active stroke captures the plane, field, operation and settings at press time. The paint journal remains independent of the geometry journal.

For a sample center `v`, dab center `p` and radius `r`, the brush uses `length(v-p)/r` with all three coordinates in world metres. Outside the unit sphere no writes occur. Within the falloff band the weight uses smoothstep multiplied by strength. Fill uses uniform strength inside the sphere. Smooth samples six neighbours from the pre-dab image. Stroke spacing, linear working precision, regional notifications and persistence follow the [field contract](w11-volumetric-fields.md).

## Rendering contract

* The camera mesh variant uses a signed world clip distance. Mesh and field journals stay unchanged. Grass visibility rejects distant clipped roots. Blade draws test their own root without discarding the cached instances.
* Density on the final draw cover supplies the cap. A compute dispatch packs pairs of adjacent density bytes across a 33 × 33 slice, including the positive halo. The snapshot starts with a 2,048-byte copy of the Marching Cubes table. Each page uses 2,208 bytes including its header and padding in a lazily allocated, double-buffered store. The existing compute-to-graphics fence protects each snapshot.
* The camera pass draws depth-tested plane quads. Empty and full cells have constant classifications. Mixed cells use the same Marching Cubes table, threshold and interpolation as the mesh. The pixel shader intersects the segment to a known corner against the local triangles. This handles separate contours inside a cell and avoids depending on a watertight mesh for stencil winding.
* Cap pixels carry a distinct G-buffer marker. Field sampling composites over those pixels only. Retained surfaces still occlude the cut. Sky, openings and unrelated geometry remain separate. See [streaming and counters](w111-section-streaming.md) for Vista, geometry and material feedback.

## Reproduce the evaluation

Use PowerShell 7.3+, VS 2022 x64, the Release DX12 build and the verified source and asset bindings from the [field build guide](w11-volumetric-fields.md). Keep reports, test outputs, asset maps and writable preferences inside the lease. Use a fresh directory for every replay set. The Mountain save requires enough space for its standalone terrain layer.

~~~powershell
./tools/isolith_build.ps1 -Jobs 4 -Targets EditorApp,NativeVoxelTests
py -3.12 -B tools/isolith_dev.py
py -3.12 -B tools/w11_mountain.py
./out/dev/NativeVoxelTests.exe
./tools/test_w11_fields.ps1 -Output "$slotRoot/tmp/field-tests" -MigrationScenes out/w11/migration/assets/scenes
py -3.12 -B tools/test_w111_cap.py
& $slotTool benchmark -Slot $slot -Session $session -Run {
    py -3.12 -B tools/w111_run.py $reports normal normalCave stationary sweep unculled caves island fly oblique frontal stroke reopen eviction
    if ($LASTEXITCODE) {throw 'Section replay failed'}
    py -3.12 -B tools/w111_run.py "$reports/timing" sweep caves reverse --timings-only
    if ($LASTEXITCODE) {throw 'Motion timing failed'}
}
py -3.12 -B tools/w111_check_input.py "$reports/oblique/input.csv" "$reports/frontal/input.csv"
py -3.12 -B tools/w111_metrics.py $reports
py -3.12 -B tools/w111_metrics.py "$reports/timing"
$snapshot=(Get-ChildItem "$reports/stroke/saved.layers/*/fields.vvf").FullName
./tools/test_w11_fields.ps1 -Output "$slotRoot/tmp/field-snapshot" -MigrationScenes out/w11/migration/assets/scenes -SectionSnapshot $snapshot
~~~

The two input cases inject events into the editor input queue, including actual panel clicks, viewport capture, paint and flight. They do not test physical hardware. The separate terrain scripts drive deterministic field and camera operations. Trace files and commands are adjacent to the captures. The movement interval is frames 55 through 126, inclusive. Frames 128 through 171 measure recovery. The graphics frame spans the timestamped Direct3D queue. Main frame time also includes waits and screenshot capture. CPU PageID preparation includes the nested readback duration.


## Baseline and comparison

The four baseline directories come from the Wave 11 Release binary at `8048906` with its own asset map. Inside its own serialized benchmark, set `ISOLITH_EV`, `ISOLITH_VSYNC` and `ISOLITH_GRASS_MODE` to 0 and `ISOLITH_GRASS_PIPELINE` to 1. Run `py -3.12 -B tools/w9_run.py <folder> --trace --shots --frames 125 --pose -105.47 34 8 .55 12`. Keep the resulting scene subdirectory inside each folder.

| Folder | Variations |
| --- | --- |
| base | Leave ISOLITH_MOUNTAIN_FIELDS unset |
| baseCave | Use `--scene MountainCaves --pose 468 32 -349 .80 30` in place of the Mountain pose |
| baseSection | Set ISOLITH_MOUNTAIN_FIELDS to section |
| baseSweep | Same as baseSection with `--frames 175 --script <sweep/actions.json>` in place of the 125-frame limit |

With those baseline directories under the report root, use `py -3.12 -B tools/w111_review.py $reports` with Pillow installed. This builds the interactive gallery and checks both input traces and residency. Keep the report tree together. The original Wave 11 exact-pixel checks use raw sections to remove the moving terrain and temporal lighting from the comparison. The new snapshot check compares the actual editable values on every field page.
