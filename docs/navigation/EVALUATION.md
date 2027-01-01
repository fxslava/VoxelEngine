# Independent navigation evaluation

Three fresh reviewers received scenario prompts and the checkout location. Each began from [AGENTS.md](../../AGENTS.md) and the [task map](../TASK_MAP.md), then verified the route in source at `bf6b9680a7a6a49009f961d436634eb19813f417`. The branch-local vehicle scenario used `f7817406a933ed979e13ff0dd4fdf76e8bc86b31`.

A scenario succeeds when the documented route identifies a subsystem, a confirmed implementation symbol, a contract, an applicable check and a cross-system consequence. The first pass counted routes recovered through linked subsystem material and recorded direct-route errors separately. All 22 scenarios were recoverable. Sixteen updated or adjacent routes were checked again against the stricter criterion that the directly named paths, symbols and checks also apply. All 16 passed. Reviewers inspected CMake registrations and drivers. This was a documentation and source check.

## Scenarios and results

Every row passed on eventual navigation. A checkmark in the retest column records a second strict source check after revisions.

| # | Prompt | Verified route and consequence | Initial token estimate | Retest |
| --- | --- | --- | ---: | :---: |
| 1 | Launcher uses the wrong backend | [Application](../systems/application.md), `cudaAvailable` / `retryNative`, adapter and backend prerequisites; `NativeVoxelContracts` and mapped launch. Backend selection changes terrain production. | 2,336 | |
| 2 | Startup stalls | [Application](../systems/application.md), `queueBootSteps` / `BootTask::poll`, join before main-thread finalization; private boot/quit. Asset loading can hold the splash while rendering continues. | 2,628 | |
| 3 | Missing pages while flying | [Streaming](../systems/terrain-streaming.md), `planResidency` or native `Density::stage`, distinguish backed, ready and drawable; CUDA `DensityPager` or native `NativeDensity`. | 4,278 | ✓ |
| 4 | Clipmap across zero | [Spatial contract](../contracts/spatial-pages.md), `clipFloorTo` / `floorDiv`; `ToroidalWindowPlacement`. Signed rounding changes the sectors and neighbors available to meshing. | 2,744 | |
| 5 | Reduce density VRAM | [Streaming](../systems/terrain-streaming.md), `cascadeWindowDim` or native `initializeResources`; `ClipWindowContainment` or `NativeMeshGPU`. Smaller caches can reduce halo coverage. | 4,404 | ✓ |
| 6 | Terrain LOD popping | [Geometry](../systems/terrain-geometry.md), `refineCoverage` or `buildVistaRenderList`; `NativeVoxelContracts` or `VistaRender`. Coherent replacement coverage prevents gaps and overlaps. | 3,899 | ✓ |
| 7 | Mesh publication stalls | [Backend ordering](../backends/terrain-compute.md), `frameSyncFor` or `meshOperations`; `FrameSync` or `NativeMeshGPU`. An unpublished fence can stop draw consumption. | 4,071 | ✓ |
| 8 | Floating grass after edit | [Fields and vegetation](../systems/fields-vegetation.md), `GrassEdits::update` / `SurfaceDensity::prepare`; fixed-route edit and undo. Revised density invalidates cached placement. | 1,310 | ✓ |
| 9 | Change editable field format | [Fields and vegetation](../systems/fields-vegetation.md), `Library::update`, `readArchive` and `encodePage`; `TerrainEditing` and old/new round-trip. Archive and GPU encodings serve separate consumers. | 2,065 | ✓ |
| 10 | Colormap missing on reopen | [Edits and persistence](../contracts/edits-persistence.md), `writeScene` / `readProcedural`; standalone VVC case in `NativeVoxelContracts`. Manifest selection restores terrain tint. | 1,710 | ✓ |
| 11 | Add a sculpt brush | [Authoring](../systems/editor-authoring.md), `TerrainTool` / `submitStroke`; `NativeVoxelContracts` and seam stroke. Brush publication drives mesh, collision and vegetation. | 2,021 | ✓ |
| 12 | Tool hotkey conflict | [Authoring](../systems/editor-authoring.md), `ContextResolver::rank` / `BrushManager::route`; `EditorShortcuts`. Modal gesture ownership affects editor input. | 1,724 | ✓ |
| 13 | Import or reproject terrain | [Authoring](../systems/editor-authoring.md), `selectImport` / `projectTerrain`; native import fixtures and reopen. Projection omits volumetric overhangs. | 1,689 | ✓ |
| 14 | Extend scene serialization | [Edits and persistence](../contracts/edits-persistence.md), `EditorScene::beginSave` / `SceneSerializer::toJson`; native snapshot and CUDA identity tests. Stable IDs and snapshots affect commands and Play. | 1,612 | ✓ |
| 15 | Fix missing terrain collision | [Physics](../systems/physics.md), `collisionSamples` / `VoxelCollisionBridge::install`; `TerrainPhysics`. Positive halo and fresh tickets protect seams independently of visible LOD. | 2,854 | ✓ |
| 16 | Change vehicle suspension | [Branch-local vehicle](../systems/physics.md#unmerged-vehicle-runtime), `BuggyConfig` / `configure`; branch buggy tests and rough/jump replays. Travel and contact affect wheel poses. | 2,788 | ✓ |
| 17 | Add a graphics pass | [Rendering](../systems/rendering.md), `HybridPipeline::buildPipeline` / `renderGraph::compile`; toggle and resize with D3D12 validation. Access declarations and pass order govern producer/consumer resources. | 2,408 | |
| 18 | Indirect terrain draw vanishes | [Rendering](../systems/rendering.md), `IndirectVoxelPass::addToGraph` / native `PageCull::filter`; cull toggle and `NativeMeshGPU`. Packet readiness and per-view filtering are separate. | 3,167 | ✓ |
| 19 | Graph node binding fails | [Material graphs](../systems/material-graphs.md), `sg::generate` / `generateMaterial`; `GraphTests` and opt-in acceptance. Preview and terrain can publish different bindings. | 2,190 | |
| 20 | Investigate performance regression | [Validation](../workflows/validation-release.md), `Profiler` / `dumpProfileReport`; serial matched Release replay. Host waits and GPU timestamps carry different evidence. | 2,460 | |
| 21 | Qualify portable startup | [Delivery](../workflows/validation-release.md#release-and-package-routes), profile-specific assembly and smoke tools. Extraction reveals package inputs hidden by developer paths. | 1,637 | ✓ |
| 22 | Compare native DX12 and CUDA | [Backends](../backends/terrain-compute.md), `Dx12EditorWorld::tick` / `EditorVoxelWorld::extractForCamera`; matched replay and backend-specific tests. Both feed D3D12 with different resource and fence contracts. | 5,113 | ✓ |

## Corrections and reading cost

- Corrected the CUDA LOD anchor, split native and CUDA residency/budget/queue routes, and replaced generic or indirect test references with applicable registrations.
- Distinguished height from volume grass, VVC from editable VVF, field archives from GPU encodings, and scene sidecars from ECS serialization. Replaced the brush and import test pointers with native coverage.
- Scoped camera contact, branch-local vehicle instructions, native culling and package qualification to their applicable paths. Made the backend map the first read for a direct backend comparison.
- Reading estimates use UTF-8 bytes divided by four for the selected initial Markdown passages including agent navigation. They exclude source, tool output and the external workspace skill. Reviewers selected relevant rows and sections. Whole-file reading is more expensive.
- First-pass median estimate **2,434 tokens**, range **1,310–5,113**. Twenty-one of 22 first-pass routes were below 5,000. The DX12/CUDA comparison was the longest route; its revised retest measured **about 3,511 estimated tokens**.
