# Wave 14 geometry exchange

## Try the editor

Use the S04 development build from `feature/geometry-io`. Run either command from integration in PowerShell 7.3 or later. Each launcher waits for the editor to exit under the shared adapter lock. If the lock is busy, leave the other session running and retry after it finishes.

```powershell
./tools/w14_launch.ps1 Mountain
./tools/w14_launch.ps1 MountainCaves
```

The demonstrations open standalone snapshots in the sibling reports directory. The two placed solids share the same closed OBJ asset. Select a child in World Outliner to inspect its transform, source dimensions and parent operation in Details. Toggle either layer for a comparison. Use Save As for experiments. Move a scene together with its adjacent layers directory. The exported OBJ and ISOLITH mesh files are independent.

- **File → Import OBJ** or drop an OBJ on the window. Choose scale and up axis, then select Static Mesh or Mesh Solid. The file picker also accepts a saved `.isomesh`. Drop queues files for confirmation. No drop creates a viewport object.
- **Asset Manager** accepts OBJ or saved mesh files through Open. Select an imported tile under Meshes. Technical Assets also contains validated solids. Each tile has a unique ID and reports its source, bounds and triangle count. File → Export Selected Mesh and the outliner context action write object-space geometry without instance transforms or geological materials.
- **File → Create Mesh Solid** opens diagnostics for the selected asset. Validate a Static Mesh to produce a separate reusable solid. Welding and orientation repair are explicit. Save asset writes an independent `.isomesh`.
- **Placer** accepts a double-click in Asset Manager, an internal drag or its own asset combo. Orbit the preview, adjust radius, scale and rotation, and choose a CSG operation. Subtract defaults to a centered anchor so the cutter intersects the hit surface. Select Place and Rotate to pin the contact on the first click and commit the angle on the second. Escape cancels. Undo removes one instance and its procedural wrapper. The normal global modes, Details, undo and scene save are shared with other Technical Assets.
- **File → Export Terrain** uses the entire world by default. Choose a region in metres for smaller output. Select extraction LOD independently of the camera. The estimate assumes one sheet. Complex terrain can exceed it. Leave the scene unchanged while streaming. Cancel discards staging files.
- **Inspection → Export Isolation Box** or the matching File action uses the inspection bounds, including when previewing the outside. Surface Only leaves the clipped edges open. Closed Solid caps the intersection and always welds seams. Check validation to register the result in the current scene. The OBJ remains available on validation failure. Choose region-local coordinates for a reusable part near the origin. Lower LOD numbers retain finer detail. The default 100,000-triangle budget applies to solid import only. Neither export mode cuts the source. Subtraction is a subsequent Placer operation.

## Ownership and Wave 13.1 contract

Integrated against Wave 13.1 at `3ce4977e`. The branch incorporates this revision through merge `aa5c177a` after the Wave 14 checkpoint `0409da0e`.

| Owner | Calls and data |
| --- | --- |
| Import or future MCP command | `geometry::importObj`, `prepareMesh` or `loadMesh` returns a new validated value and structured report. On success register with `editor::geometryLibrary(scene).add(std::move(mesh))`, mark the scene dirty and use the returned immutable asset. |
| Asset Manager | Enumerate the scene library by ID. Display the source label, intent, bounds and triangle count. Library entries own geometry, including UV and normal seams. The URI is `geometry://` plus the stable ID. A scene switch invalidates lookups in the previous library. Do not treat the URI as a disk path. |
| Placer preview | Resolve the URI with `Library::resolve`. Use positions and indices for the existing preview, radius, pivot and support calculation. Use the same ID for repeated instances. External file drops enter import. Internal drag payloads carry the registered URI. |
| Placer commit | Pass the resolved ID, final `core::transform` in metres and radians, layer blend and display name to `editor::instantiateGeometry(scene, history, id, pose, blend, name)` on the scene thread. A null entity means the operation could not commit. The function owns selection and the single undo command. Do not wrap it a second time. |
| Static Mesh | The normal mesh entity and `AssetManager::registerGeometry` upload use the referenced asset. Render corner seams expand only in GPU buffers. No density leaf is registered. |
| Mesh Solid | The normal procedural layer owns the operation. Its child owns the transform, primitive tag and immutable mesh reference. The terrain compiler shares a BVH per asset. No stamp, ghost, or direct triangle drawing contributes to density. |
| Snapshot and undo | Scene JSON embeds each library entry once under `geometry`. Entities reference IDs through `meshSolid` or mesh URI. The decoder verifies contents, intent and links before replacing the registry. Entity undo records retain IDs and resolve them within the same scene. Imported assets persist after deleting their last instance. |

For changes to the immutable payload, validate a new value and publish its new ID. Repointing an instance must participate in editor history. External drop and Asset Manager Open both route to the geometry import dialog. Existing material assets, brush semantics and layer registration stay with their respective owners.

## Algorithms and verification

- [OBJ parsing, identity and validation](w14-mesh.md)
- [Terrain extraction, numerical conventions and bounded storage](w14-terrain-export.md)
- [Acceleration, density, invalidation and measured CPU costs](w14-density.md)

The native CMake targets `GeometryChecks` and `NativeVoxelTests` build the focused drivers and existing contract suite. Run `Geometry_mesh.exe` and `Geometry_export.exe` with separate new scratch directories. Run `Geometry_density.exe` without arguments. The scene test covers removal of external input, static and solid references, undo, sharing and malformed snapshots.

Use Python 3.12 and the private verified asset map. The replay needs psutil. The independent analysis uses NumPy and Trimesh. Use fresh output directories for new replays. In the integration checkout, set the slot and session from this lease.

```powershell
$env:W14_OUTPUT = (Join-Path (Split-Path $PWD) 'replay')
./tools/isolith_slot.ps1 benchmark -Slot $slot -Session $session -Run {
    foreach ($name in 'Mountain','MountainCaves') {
        py -3.12 -B tools/w14_roundtrip.py $env:W14_OUTPUT $name
        if ($LASTEXITCODE) {throw "Replay failed for $name"}
    }
}
py -3.12 -B tools/check_w14_roundtrip.py "$env:W14_OUTPUT/Mountain" "$env:W14_OUTPUT/MountainCaves"
```

The replay samples two columns 64 cells apart, clips the first at LOD 0, imports a closed local OBJ, and subtracts it from the second. It captures the actual density, positive halo and DX12 collision triangle emitter before and after the edit. The command history removes and restores the layer. The script tests a coarser extraction and saves a standalone scene. A second process reopens it with both source files renamed. The independent checker verifies open edges lie on clipping planes, checks volume and winding, measures corresponding vertex displacement and compares before/undo and after/reload OBJ bytes. A zero difference between exports does not imply a continuous SDF can preserve detail below voxel pitch.

Working set is the peak reported by the process during each run. DXGI figures are the largest logged local plus nonlocal usage at frame 1 and every 30 frames. They include editor and scene resources and can miss transient allocations. The measurements do not isolate the cost of the mesh shader. The CPU timing table separates BVH construction and evaluation.

## Integrated Release evaluation

The S04 evaluation is under `reports/production` inside the slot. Open `Geometry.html` there to compare the actual captures. `LaunchMountain.cmd` and `LaunchMountainCaves.cmd` in the parent reports folder open the interactive snapshots under the shared lock. Earlier checkpoint evidence remains in the parent folder.

On the UHD 630, `tools/w14_direct.py` selected an Isolation Box, wrote both OBJ modes, registered the closed import and selected its Asset Manager entry. Replay sets Placer parameters directly, then uses the editor input route for placement, pinning, rotation, cancel, undo and redo. Camera contact is off for scripted teleports because it can stop the camera between the source and destination. The collision probes independently sample the composed terrain and run the production DX12 emitter. Each probe reports four adjacent pages, including their positive halos. Counts include repeated samples on shared faces and exclude other vertical pages. This verifies collision surface changes, without simulating rigid-body motion.

The two instances share a single scene asset. Placer used a 4.2 m radius, local scale factors (1.12, 1.50, 0.93), 18° yaw and surface alignment. The second commit also had 0.96 radians of pointer rotation. The scene stores the fitted transforms, one Union and one Subtract wrapper. In both tests the undo OBJ matched the union, redo matched subtraction, and a fresh editor reproduced the final OBJ and per-page collision counts with the import sources unavailable. The comparison uses the composed 48-cell target region at LOD 0. The independent topology check also verified that each exposed edge of the source Surface Only mesh lies on a box face.

| Measurement | Mountain | MountainCaves |
| --- | ---: | ---: |
| Closed vertices / triangles | 3,418 / 6,832 | 3,170 / 6,336 |
| Open triangles / boundary edges | 4,516 / 204 | 3,822 / 178 |
| Closed boundary / non-manifold edges | 0 / 0 | 0 / 0 |
| Closed volume (m³) | 422.777 | 470.382 |
| Closed export (ms / MiB per second) | 20.23 / 31.68 | 24.99 / 22.71 |
| Import with validation (ms) | 57.26 | 53.32 |
| Largest OBJ displacement (µm) | 1.199 | 0.908 |
| Occupied samples, original → union → cut | 69,075 → 69,505 → 68,779 | 103,508 → 103,881 → 102,812 |
| Collision triangles | 10,571 → 11,011 → 11,927 | 15,095 → 15,017 → 15,679 |
| Terrain triangles, original → final | 26,800 → 30,868 | 28,794 → 31,450 |

A separate MountainCaves replay imported the open surface and the closed solid into the same Asset Manager. Placer selected the open surface and committed two static instances, including a rotated placement. Density exports and collision data remained byte-identical across placement, undo, redo and reload with all three source files moved aside. The inputs have no baked materials, so these static surfaces use the editor default material.

### Original terrain slab

The 65,536-triangle threshold was authoring policy. Index and BVH encodings have no 16-bit triangle counter. The separate default is now 100,000, inclusive. The mesh checks accept that exact count, reject 100,400 and still enforce an explicitly requested 65,536 cap. Ordinary OBJ export and static import remain independent. The regenerated wide OBJ is byte-identical to the original (SHA-256 `de6e0f37c8fb44e17c16302eaa0b508ed9ef26108498935b38202160d306615d`). All 47,042 vertices and 94,080 triangles passed validation and reached the Direct Mesh evaluator without repair, simplification or baking. Trimesh confirmed a single watertight component enclosing 13,824 m³.

On the integrated CPU driver, standalone import took 474 ms and peaked at 21.1 MiB process working set. In-memory revalidation took 366 ms. The full persistence test peaked at 43.8 MiB. The CPU evaluator measured 2.19 µs per aligned sample with a 2 m band. The density guide gives other angles, bands and complexity limits.

The DX12 stress test used MountainCaves with the Isolation Box disabled, camera fixed, a 960 × 600 target and a 512 MiB mesh budget. The instance used X/Z scale 0.25, Y scale 1.5, and yaw 0.27 radians. That changes its footprint to 24 × 24 m while retaining every triangle. Editor import and validation took 641.83 ms. Constructing the 65,535-node BVH took 87.37 ms. Its packed size was 5,484,000 bytes. Peak editor working set was 1,497 MiB and the largest sampled DXGI reading was 1,345 MiB, including scene resources.

For chunk (95, 4, 42), 16 repetitions following warm-up gave median GPU density plus copy times of 0.157 ms before and 5.843 ms after placement. Corresponding synchronous CPU wall times were 0.524 and 10.767 ms. The same probe changed from empty (0) to occupied (145). The GPU measurement includes other density work and copy costs. The separate CPU benchmark isolates triangle evaluation.

| Fixed camera, 34 frame intervals per phase | Before | Placed | Moving |
| --- | ---: | ---: | ---: |
| Frames per second | 24.77 | 29.65 | 18.31 |
| Median GPU frame (ms) | 39.03 | 33.65 | 41.20 |
| Median frame interval (ms) | 39.71 | 34.02 | 51.00 |
| 95th percentile interval (ms) | 45.49 | 37.37 | 79.62 |

Motion changed translation by 0.125 m and yaw by 0.015 radians each frame. Windows avoid captures and import stalls. The slab changes visible coverage and page demand, so stationary FPS cannot isolate density cost. Interactive transforms can outpace terrain and material refinement. Close views can show coarse texture tiles while pages regenerate. These measurements cover a shallow watertight terrain slab. They do not establish a performance guarantee for a mesh with many overlapping shells.

### Repeat the integrated checks

Use a fresh output directory and the slot-local Python dependencies. Run these commands inside the same benchmark block as above, checking each exit code. The static variant also imports the open surface and selects it independently from the solid. For new input, generate `wide.obj` with `Geometry_export.exe` first.

```powershell
py -3.12 -B tools/w14_direct.py $env:W14_OUTPUT Mountain
py -3.12 -B tools/w14_direct.py $env:W14_OUTPUT MountainCaves
py -3.12 -B tools/w14_direct.py "$env:W14_OUTPUT/static" MountainCaves --static
py -3.12 -B tools/w14_direct.py $env:W14_OUTPUT wide --wide "$env:W14_OUTPUT/cpu/export/wide.obj"
```

Outside the block, run `tools/check_w14_roundtrip.py` on both scene folders and `tools/w14_report.py` on the output root. The integrated native suite passed 509 tests. The CPU geometry drivers, independent topology checks and DX12 runtime measurements are separate.

## Checkpoint results on Intel UHD 630

The private native Release run used a 960 × 600 scene target. Each test clipped a 9.765625 m cube spanning eight LOD 0 chunks at 0.48828125 m pitch. Both solids passed validation without repairs. Trimesh 5.2.6 independently confirmed watertightness, orientation, positive volume and zero non-manifold edges. Every open edge of the surface-only outputs lay on a clipping plane.

| Measurement | Mountain | MountainCaves |
| --- | ---: | ---: |
| Closed vertices / triangles | 3,418 / 6,832 | 3,170 / 6,336 |
| Enclosed volume (m³) | 422.777 | 470.382 |
| Closed OBJ bytes | 672,087 | 594,992 |
| Export (ms) | 20.29 | 23.05 |
| Export (MiB/s) | 31.59 | 24.61 |
| Import with validation (ms) | 116.87 | 115.53 |
| Maximum vertex displacement (µm) | 0.661 | 0.661 |
| Probe density before → cut | 187 → 0 | 255 → 0 |
| Collision triangles in probe chunk | 1,544 → 2,436 | 3,106 → 3,150 |
| Surface triangles before → cut | 11,846 → 18,002 | 11,150 → 13,626 |
| Cut at LOD 1, triangles | 4,072 | 3,150 |
| Peak process working set (MiB) | 1,597 | 1,472 |
| Maximum sampled DXGI usage (MiB) | 1,331 | 1,329 |

Undo and reload comparisons were byte-identical in both tests. Mountain's cut through two steep surfaces left nine small detached pieces at LOD 0. These disappeared in the LOD 1 extraction. No smoothing or automatic removal was applied. MountainCaves used a surface column near the entrance. The separate synthetic tests exercise enclosed cavities and disconnected shells.

The collision check measures the production density samples and emitted triangles. It does not simulate a moving rigid body. Grass and virtual material updates consume the accepted dirty bounds. There was no separate vegetation distribution benchmark. These checkpoint tests predate the integrated Placer run. They exclude CUDA and a full-resolution export of the entire Mountain world. The whole-world driver uses a bounded synthetic world.

Use `tools/w14_report.py` with the reports directory after the independent comparisons and preview captures to rebuild the local HTML comparison. The CPU test directory contains the full native contract log, validation JSON, acceleration CSV and synthetic export examples. The native suite passed all 508 tests, including the geometry scene test.
