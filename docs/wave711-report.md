# ISOLITH 7.1.1 • Mountain sections

Evaluation build for Windows x64, based on local develop `e8b66d42c589b47e00d806df73f5f574386c25fb`. The package receipt in `config/wave6.json` records the tested revision, edition and file hashes. The historical packaging driver retains its filenames. The Portable edition includes CUDA and DX12. The DX12 edition was configured with CUDA disabled. All measurements used one Windows host with a Ryzen 5 7500F and GeForce RTX 5070.

## Field and authoring model

A spline is a UUID-addressable CSG primitive. Transform parents, visibility, layer order, scene saves and history follow the existing scene mechanisms. Points carry local position, Hermite derivative, full width, full height, radius and roll in degrees. Zero derivative requests automatic tangents. Cubic subdivision uses a chord error target of 2.5 cm, with up to 512 chords per span. Dimensions and banking ease between knots. Parallel transport handles vertical runs, with re-leveling at suitable nonvertical knots and closure correction on the final span. Caps clip adjacent chords against a common end plane. The minimum over chord fields gives a single solid through overlapping segments. The field approximates distance near sharp bends and noncircular joins.

Custom profiles reference a primitive, an operator, a layer or a transform group. The compiler resolves a source-only postfix program. A CPU interpreter uses the same primitive distances as picking, including rock displacement. A 257 × 257 float grid caches the resulting section, sampled bilinearly by CPU and GPU. The local XY slice accepts an origin and Euler rotation. It is fit to conservative bounds before profile scaling, offset and roll. Edits to the resolved source invalidate its consumers, including changes inside an unchanged bounding box. Profile-only nodes stay out of terrain composition. A reference subtree containing a sweep or terrain is invalid, which also prevents cycles. Tiny contours, unusually large source bounds and thin ribbons can lose detail at the slice or density pitch.

## Scheduling, memory and persistence

A compiled sweep occupies one CSG leaf. The same shader source runs on CUDA and DX12, with different buffer readers. An ordered stack consumes floating distances before the existing final density quantization and coarse four-tap filter. Chords cost 128 bytes and BVH nodes cost 32 bytes each. A custom slice adds 264,196 bytes per cached consumer. A batch uploads each referenced sweep once. No new terrain, density-slot, mesh or collision pool was added.

Hermite dependencies and incoming frames decide which spans require new geometry. Old and new chord records, endpoint clip planes, transform, blend reach and profile dependencies determine dirty bounds. Changed regions feed the 11-level paging and collision paths. Separate halo-aware page checks prevent distant old and new footprints from invalidating the gap. A drag temporarily registers a high-priority Vista request near the handle. Authoring samples and physics still use independent residency. Spans are reused, but comparing points, copying retained chords, packing the contiguous BVH and rebuilding page occupancy still incur work proportional to the path or grid. The bake estimate is conservative. Private sampling skips empty sweep pages, and transactions mask only changed samples.

The demo starts from MountainVirtual and the existing material field. Both editions committed the west adit across 25 fine and 19 ancestor pages, then sculpted 2 fine and 11 ancestor pages. The supplied gallery uses the DX12 save with 11 live paths. Reopen tests used the other backend's save in both directions. The original Mountain and Wave 7.1 chamber are separate scenes. Global intersection masks retain the existing live-only bake restriction. Adaptive density storage remains reserved for 7.2.

## Measurements

| Release check | Result |
|---|---|
| CPU sweep, 2,048 m, 256 spans, 462 chords | 137,656 bytes of host capacity, 88,672 bytes of GPU records |
| Move point 128 laterally by 1.25 m | 4 spans recomputed, 28 old/new boxes, all within Z 990–1058 m |
| 100,000 CPU distance queries within a 2 m band | 2.07 chord tests per query, 137.4 ns per query |
| 250 incremental CPU compiles | 77.81 µs per edit on average |
| DX12 viewport drag | 4.76 ms median, 35.70 ms p95, 39.99 ms max |
| CUDA viewport drag | 19.95 ms median, 61.54 ms p95, 125.68 ms max |
| Mountain stress scene | Both backends completed 20 successive knot changes and 300 frames |

The viewport replay injects ImGui events at 1280 × 720, edits a three-point spline and measures CPU wall time from input to renderer return. Each row uses 16 drag frames and excludes frame 59, which also did screenshot readback. This measures submission latency. Display latency, complete page convergence and per-segment GPU nanoseconds were not separately timed. The comparison page shows raw editor captures. In the first frames after redo, CUDA showed transient incomplete coverage. At frame 135, the mean absolute RGB difference between editions was 0.90 on a 0–255 scale. Across six gallery views it ranged from 0.002 to 2.015. Streaming and sampling can produce different silhouettes during refresh.

## Validation and reproduction

- Release builds use CMake preset release with VOXEL_ENABLE_CUDA set to ON and OFF in distinct trees. NativeVoxelTests passed 469 tests. EditorShortcutTests passed 25. SplineSweepTests passed the profile, frame, degeneracy, loop, cap, self-intersection and long-path checks. The focused CudaAlgoTests run passed 53 cases. NativeDensityTest --hybrid-only passed its existing hybrid and halo probes with a clean DX debug layer.
- Run ReplaySplineGallery.cmd on each edition. The ten L0 density probes returned **0, 149, 0, 0, 255, 0, 0, 0, 255, 0** on both. They cover the live bore, fractional wall, baked bore, custom void and casing, three samples straddling a page boundary, displacement and undo. The separate input replay in Modeling.md covers placement, dragging, undo, redo, close, reverse, open and delete. The entire shortcut space and every combination of profile and blend were not exhaustively replayed.
- Nested contact trials traveled 29.14 m through Switchback and 25 m through the baked west adit with no blocks or producer failures on either backend. A separate slab test crossed a live spline bore in both directions. Moving the middle point sideways by 12 m restored contact at Z −3.352 m. Returning the point reopened the route. Deleting the cutter from outside restored the same stop. CUDA needed longer dwell before deletion. A short run left the camera enclosed while travel was guarded. Automatic escape from solid terrain is not guaranteed.
- The standalone camera commit exercised LaunchEditor.cmd on both editions, LaunchCUDA.cmd on Portable and LaunchDX12.cmd on DX12, without physics flags. Each started in Foundry, switched to a modified Foundry scene and stopped at Z −13.352 m against the new 13 m sphere. Explicit Off persisted. The toolbar, panel, F6 and remapped F8 were checked interactively. Legacy heightmap URI and frozen entity scenes report unavailable collision. Use an imported terrain journal for collision.
- To regenerate construction inputs, run python tools/spline_gallery.py against a clean MountainVirtual.scene with its layers and material sidecar. Run tools/spline_build.json through --terrain-script on Construction.scene and save as SplineGallery.scene. The package includes a separate editable LongRun scene, replay scripts and a local comparison page. The command line replay opens a fresh scene each time. Use Save As to preserve authoring changes.
