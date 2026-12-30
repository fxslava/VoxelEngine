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
