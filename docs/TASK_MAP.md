# Engineering task map

Pick a row by symptom. Its section supplies the minimum subsystem reading and the shared contract to preserve. Read the row's start symbol and follow the conditional path only if that trigger applies. Test names are CTest filters unless a script or interactive check is named. See [validation and delivery](workflows/validation-release.md) for executable, backend and adapter prerequisites.

## Application and startup

Minimum [application](systems/application.md). Preserve backend selection, startup ownership and [GPU lifetime](contracts/gpu-execution.md) for world or graphics changes. Open terrain pages only when boot reaches the world step.

| Task | Start at source | Follow if needed | Validate |
| --- | --- | --- | --- |
| App selects the wrong backend | [`wmain`, `cudaAvailable`](../src/editor/backendLauncher.cpp) | [`selectBackend`, `retryNative`](../src/editor/backendSelection.h) if probe, forcing or retry differs | `NativeVoxelContracts`; inspect resolved backend in a mapped launch. |
| Editor fails during startup | [`initializeCritical`, `queueBootSteps`](../src/editor/editorApp.cpp) | [`BootTask::run`](../src/editor/bootTask.cpp) if the splash is stuck | Reproduce the failing stage in a private runtime. |
| Add a graphics preference | [`EngineConfig::load`, `save`](../src/core/engineConfig.cpp) | [`initializeCritical`](../src/editor/editorApp.cpp) for editor-specific settings | `EngineConfig`; save and reopen the same private profile. |
| Choose native vs CUDA build target | [Native targets](../cmake/NativeDX12.cmake), [CUDA targets](../CMakeLists.txt) | [`EditorCuda`](../src/editor/CMakeLists.txt) for editor linkage | List CTest tests in the configured build and build the named target. |
| Replay starts at wrong camera | [`EditorApp::updateCamera`](../src/editor/editorApp.cpp) | [camera state](../src/editor/cameraState.cpp) if persisted camera differs | `CameraState`; compare the initial replay frame and exit. |

## Streaming and spatial identity

Minimum [terrain streaming](systems/terrain-streaming.md) and [spatial identity](contracts/spatial-pages.md). Read [backends](backends/terrain-compute.md) if the symptom is backend-specific. Open render code after confirming residency and payload readiness.

| Task | Start at source | Follow if needed | Validate |
| --- | --- | --- | --- |
| Missing voxel pages while flying | CUDA [`VistaManager::publish`](../src/compute/svo/vistaManager.cpp) and [`planResidency`](../src/compute/svo/globalPageManager.cpp); native [`Density::occupied`, `stage`](../src/dxcompute/density.cpp) | CUDA [`CoarsePager`](../src/compute/svo/coarsePager.cpp) for reserved/unfilled; native [geometry `tick`](../src/dxcompute/virtualGeometry.cpp) for admitted pages | CUDA `Vista`, `DensityPager`; native `NativeVoxelContracts`, `NativeDensity`. Replay cold and converged. |
| Clipmap fails crossing negative coordinates | [`cascadeWindowOrigin`, `clipFloorTo`](../src/compute/svo/coarsePageSpace.h) | [`floorDiv`](../src/compute/streaming/packetSpace.h) if storage keys differ | `ToroidalWindowPlacement`, `ClipWindowContainment`. |
| Changing packet layout or addressing | [`PacketCoord`, `floorDiv`](../src/compute/streaming/packetSpace.h) | [packet container](../src/compute/streaming/packetContainer.cpp) if serialized bytes change | `PacketSpace`, `PacketContainer`, `PacketIo`. |
| Pinned pages still disappear | [`GlobalPageManager::mayEvict`](../src/compute/svo/globalPageManager.cpp) | [`CascadeBudgetCoordinator`](../src/compute/svo/cascadeBudgetCoordinator.cpp) for victim/reuse logic | `CascadeBudget`, `PageResidencyPlanner`. |
| Reduce density VRAM use | CUDA [`cascadeWindowDim`](../src/compute/svo/coarsePageSpace.h), native [`initializeResources`](../src/dxcompute/virtualGeometry.cpp) and `ISOLITH_DENSITY_SLOTS` | [`UnifiedPagePool`](../src/compute/memory/unifiedPagePool.cpp) for CUDA coarse pool allocations | CUDA `DensityArena`, `ClipWindowContainment`; native `NativeDensity`, `NativeMeshGPU`. Compare memory and holes on the same route. |
| Wrong diagnostic page ID | [`FeedbackGrid`, `packPageId`](../src/core/pageIdFeedback.h) | [feedback shader](../src/shaders/pageid_feedback.hlsl) if resize or background-dependent | `PageIdFeedback`, `PageIdVisualiser`; resize the viewport. |
| Disk read appears to block streaming | [`StreamingManager`](../src/compute/streaming/streamingManager.cpp) | [packet I/O worker](../src/compute/streaming/packetIoThread.cpp) if request is outstanding | `ToroidalStreaming`, `PacketIo`; compare cold vs warm traces. |

## Geometry, LOD and backends

For geometry and LOD, read [terrain geometry](systems/terrain-geometry.md) and [spatial identity](contracts/spatial-pages.md). Preserve [GPU execution](contracts/gpu-execution.md) for resource, queue or mesh publication work. Read fields when a field participates in the failing output. The backend comparison row gives its own minimum.

| Task | Start at source | Follow if needed | Validate |
| --- | --- | --- | --- |
| Reduce terrain LOD popping | Native [`refineCoverage`](../src/dxcompute/virtualGeometry.cpp); CUDA [`buildVistaRenderList`](../src/compute/svo/virtualGeometryManager.cpp) | [`VistaRenderManager::buildCover`](../src/compute/svo/vistaRenderManager.cpp) for CUDA replacement masks | CUDA `VistaRender`; native `NativeVoxelContracts`, `NativeMeshGPU`. Replay a near/far route. |
| Terrain has holes during fine mesh starvation | [`VirtualGeometryManager`](../src/compute/svo/virtualGeometryManager.cpp) | [native residency](../src/dxcompute/residency.h) if the backend is native | `StarvedMeshPool`; inspect fallback during cold replay. |
| Cracks along chunk seams | [native mesh](../src/dxcompute/mesh.cpp), [`coarseWorldStep`](../src/compute/svo/coarsePageSpace.h) | [`collisionSamples`](../src/editor/terrainCollisionSource.cpp) if collision also has gaps | `ChunkBoundaryPadding`, `MarchingCubesTopology`; focus on positive neighbors. |
| Heightfield import shows flat or absent terrain | [`importTerrain`, `projectTerrain`](../src/compute/svo/terrainImport.cpp) | [`Density::stage`](../src/dxcompute/density.cpp) if import committed and mesh is empty | `NativeVoxelContracts` terrain import cases, `NativeDensity` for composition; reopen fixture. |
| Old mesh survives a brush stroke | [`invalidateChunk`](../src/compute/svo/virtualGeometryManager.cpp) | [native geometry](../src/dxcompute/virtualGeometry.cpp) if native; [edit contract](contracts/edits-persistence.md) for revisions | Replay across a page seam and verify neighbor and ancestor refresh. |
| New primitive composes invalid density | [`CsgTree`](../src/compute/svo/csgTree.h), [CSG compiler](../src/compute/svo/csgCompiler.cpp) | [native density](../src/dxcompute/density.cpp) for dispatch packing | `CsgCompiler`, `CsgBounds`, `NativeDensity`. |
| GPU stalls around mesh publication | CUDA [`frameSyncFor`, `withoutSimulation`](../src/core/frameSync.h); native [`tick`, `meshOperations`](../src/dxcompute/virtualGeometry.cpp) | [`EditorRenderer::render`](../src/editor/editorRenderer.cpp) for the shared CUDA simulation fence | CUDA `FrameSync`; native `NativeMeshGPU`. Inspect frame and queue markers. |
| Compare DX12 and CUDA behavior | Minimum [backend map](backends/terrain-compute.md) and [GPU ordering](contracts/gpu-execution.md). Follow [`Dx12EditorWorld::tick`](../src/editor/dx12EditorWorld.cpp) and [`EditorVoxelWorld::extractForCamera`](../src/editor/editorVoxelWorld.cpp) | Open geometry when the divergence is in LOD or draw coverage | Run native `NativeVoxelContracts`, `NativeDensity`, `NativeMeshGPU` and CUDA `FrameSync`, `PingPongMeshCache`, `VirtualGeometry` with matched scene, options and camera route. |

## Fields, colormap and vegetation

Minimum [fields and vegetation](systems/fields-vegetation.md) and [edits and persistence](contracts/edits-persistence.md). Read terrain geometry if the density or visible source surface also changed.

| Task | Start at source | Follow if needed | Validate |
| --- | --- | --- | --- |
| Change grass density | [`GrassSettings`](../src/core/grassSettings.h), [`ruleDensity`](../src/shaders/grass.hlsl) | [`GrassFields::update`](../src/renderer/passes/grassFields.h) if field-masked | Capture fixed views and compare distribution with the same seed. |
| Grass floats after terrain editing | Height placement [`GrassEdits::update`](../src/renderer/passes/grassEdits.h); volume placement [`SurfaceDensity::prepare`](../src/renderer/passes/grassSurface.h) and [`GrassVolume::revise`](../src/renderer/passes/grassVolume.h) | [`GrassPass::plan`](../src/renderer/passes/grassPass.h) if the active placement mode is unclear | Repeat a brush/edit and undo on a fixed native route, recording convergence. |
| Change editable volumetric field format | [`Format`, `Desc`, `Library`](../src/core/fields.h), [`writeArchive`, `readArchive`](../src/core/fields.cpp) for persisted VVF | [`encodePage`](../src/core/fieldCodec.h) and [`FieldAtlas::nativeFormat`](../src/renderer/passes/fieldAtlas.h) if GPU encoding changes | `TerrainEditing`; round-trip old/new fixtures and inspect paint, overlay and dependent consumers. |
| Change an imported volumetric mask format | [`Store::openDataset`, `sampleDataset`](../src/core/voxelMasks.cpp) | [`VoxelMaskPass::add`](../src/renderer/passes/voxelMaskPass.h) if source loads but view is wrong | CUDA `VoxelMasksTest*` filter; sample old and new fixtures. |
| Imported VVC colormap disappears on reopen | [`writeScene`, `readProcedural`](../src/editor/editorScene.cpp) | [colormap consumers](../src/material/terrainColor.h) if tint differs after loading; [fields](systems/fields-vegetation.md) for editable VVF color | `NativeVoxelContracts`; standalone colormap round-trip. |
| Vegetation jumps at distance transitions | [`VegetationUpload::sync`](../src/material/vegetationUpload.h), [vegetation shader](../src/shaders/geoVegetation.hlsli) | [`VistaManager`](../src/compute/svo/vistaManager.cpp) if terrain coverage also changes | Matched near/far view captures and a transition replay. |
| Field sample or paint crosses wrong axis | [field library](../src/core/fields.cpp), [field painting](../src/core/fieldPaint.cpp) | [field overlay](../src/shaders/fieldOverlay.hlsl) if only visualization is wrong | `TerrainEditing`; paint asymmetric marks and inspect section view. |

## Editor and persistence

Minimum [editor authoring](systems/editor-authoring.md) and [edit contract](contracts/edits-persistence.md). Read fields only for paint/bindings, and geometry only after confirming the edit is published.

| Task | Start at source | Follow if needed | Validate |
| --- | --- | --- | --- |
| Add a sculpting brush | [`TerrainTool`, `TerrainDab`](../src/compute/svo/terrainAuthoring.h), [`TerrainPanel::Impl`, `submitStroke`](../src/editor/terrainPanel.cpp) | [`choose`, `handleCommands`](../src/editor/sculptPalette.cpp) for action/UI; [terrain dispatch](../src/compute/svo/terrainDispatch.cpp) if GPU payload changes | `NativeVoxelContracts` height/voxel/store tests. Stroke across a seam, cancel, undo and save/reopen. |
| Add an editor control, shortcut or fix a hotkey conflict | [`EditorShortcuts::dispatch`, `ContextResolver::rank`](../src/editor/input/editorShortcuts.cpp) | [`BrushManager::route`](../src/editor/brushController.h) if modal tool context owns the input | `EditorShortcuts`; verify focus and mouse capture. |
| Undo restores the wrong owner | [`CommandHistory`](../src/editor/commands/commandHistory.cpp), [editor undo](../src/editor/commands/editorUndo.cpp) | [`TerrainStore`](../src/compute/svo/terrainStore.h) for terrain transaction history | `EditorUndo`, `TerrainEditing`; switch tools and repeat. |
| Import or reproject terrain data | [`TerrainPanel::selectImport`](../src/editor/terrainPanel.cpp), [`importTerrain`, `projectTerrain`](../src/compute/svo/terrainImport.cpp) | [terrain export](../src/geometry/terrainExport.cpp) for downstream interchange | `NativeVoxelContracts` terrain import cases. Import a bounded fixture, inspect origin and pitch, and reopen. |
| Extend scene serialization | ECS fields [`SceneSerializer::toJson`, `fromJson`](../src/scene/sceneSerializer.cpp); sidecar data [`EditorScene::beginSave`, `readProcedural`, `acceptResult`](../src/editor/editorScene.cpp) | Read the other owner if a new field selects a payload | CUDA `SceneIdentity`; native `NativeVoxelContracts`. Round-trip a prior scene. |
| Recover an interrupted save | [`editDirectory`](../src/editor/sceneEdits.h), [`writeScene`](../src/editor/editorScene.cpp) | [`TerrainStore::saveTo`](../src/compute/svo/terrainStore.h) for journal linkage | Interrupt fixture save, then verify private reopen and generation. |
| Add an editor automation command | [MCP dispatcher](../src/editor/mcpDispatcher.cpp), [author commands](../src/editor/mcpAuthor.cpp) | [spatial commands](../src/editor/mcpSpatial.cpp) if returning scene or surface query data | [Protocol checks](../tools/isolith_mcp/test_protocol.py); verify against the bound editor in a private session. |

## Physics, play and input

Minimum [physics](systems/physics.md) and [edit contract](contracts/edits-persistence.md). Read [spatial identity](contracts/spatial-pages.md) for sampling or seam changes. Open rendering only for a pose or camera presentation discrepancy.

| Task | Start at source | Follow if needed | Validate |
| --- | --- | --- | --- |
| Fix missing terrain collision | [`collisionSamples`](../src/editor/terrainCollisionSource.cpp), [`VoxelCollisionBridge`](../src/physics/voxelCollisionBridge.cpp) | [terrain demand](../src/physics/terrainDemand.cpp) if the job is never issued | `TerrainPhysics`; compare render/physics at a seam. |
| Collider stays stale after undo | [`collisionRevision`](../src/editor/terrainCollisionSource.cpp), [`TerrainPublication`](../src/physics/terrainPublication.h) | [`TerrainContact::update`](../src/editor/terrainContact.cpp) if the new revision was never submitted | `TerrainPhysics`; two revisions in flight and undo. |
| Rigid body falls or sticks in CUDA editor Play | [`EditorPhysics::step`, `describeBody`](../src/editor/editorPhysics.cpp) | [`EditorApp::updatePlayMode`](../src/editor/editorApp.cpp) if stepping or input ownership differs | Enter/exit play on terrain and confirm position/grounded behavior. |
| Change vehicle suspension | Start at [vehicle branch status](decisions/baseline.md#unmerged-branches), then [vehicle runtime](systems/physics.md#unmerged-vehicle-runtime) for branch `BuggyConfig` and `configure` | Read branch terrain collision when contact causes the symptom | Branch `NativeVoxelContracts` buggy fixtures and rough/jump replays, using managed build/runtime paths. |
| Native Terrain Contact camera becomes blocked | [`TerrainContact::update`](../src/editor/terrainContact.cpp), [`VoxelCollisionBridge::moveCapsule`](../src/physics/voxelCollisionBridge.cpp) | [`EditorApp::updateCamera`](../src/editor/editorApp.cpp) if camera mode or input differs | Check moving and stopped camera contact on a known terrain fixture. |
| CUDA Play input owns editor controls | [`routeInput`, `enterPlayMode`, `leavePlayMode`](../src/editor/editorApp.cpp) | [`inputManager.h`](../src/input/inputManager.h), [editor shortcuts](../src/editor/input/editorShortcuts.cpp) if focus is captured | `EditorShortcuts`; verify Play entry, escape and editor state restoration. |

## Rendering, resources and material graphs

Minimum [rendering](systems/rendering.md) and [GPU execution](contracts/gpu-execution.md). For authored shader graph work open [material graphs](systems/material-graphs.md) first. Leave streaming unread if the resource has reached the draw packet.

| Task | Start at source | Follow if needed | Validate |
| --- | --- | --- | --- |
| Add a rendering pass | [`HybridPipeline::buildPipeline`](../src/renderer/passes/hybridPipeline.h), [`renderGraph::compile`](../src/renderer/graph/renderGraph.cpp) | [`PipelineManager`](../src/rhi/pipeline/pipelineManager.h) for PSO/root signature | Exercise resize and pass toggle with D3D12 validation. |
| Indirect terrain draw vanishes | [`IndirectVoxelPass::addToGraph`](../src/renderer/passes/indirectVoxelPass.cpp); native [`PageCull::filter`](../src/renderer/passes/pageCull.h) and `ISOLITH_CULL` | [Spatial contract](contracts/spatial-pages.md) if the original packet misses the page; [rendering](systems/rendering.md) for CUDA packet flow | Compare native culling on/off on a fixed route and run `NativeMeshGPU`; check packet and filtered counts separately. |
| Texture/mesh missing after load | [`AssetManager`, `AssetHandle`](../src/assets/assetManager.h), [`EditorScene::resolveAssets`](../src/editor/editorScene.cpp) | [staging](../src/rhi/memory/stagingManager.h) if decoded but upload never completed | Reopen a known asset fixture, verify Ready/Failed and GPU view. |
| Resize causes GPU device error | [`EditorRenderer`](../src/editor/editorRenderer.cpp), [render-target manager](../src/rhi/memory/renderTargetManager.cpp) | [`renderGraph::execute`](../src/renderer/graph/renderGraph.cpp) if access/transition is wrong | `ViewportResize`; repeated maximize, minimize and restore under D3D12 validation. |
| Material graph node or binding fails | [`sg::discover`](../src/graph/Graph.h), [material domain](../src/graph/Material.h), [DXC](../src/graph/Dxc.cpp) | [`sg::apply`, `bakePSO`](../src/graph/Runtime.h) if only runtime fails | `GraphTests`, [graph acceptance](../tools/graph_acceptance.py) where applicable. |
| Graph parameter changes recompile unexpectedly | [`sg::apply`](../src/graph/Runtime.cpp) | [graph instances](../src/graph/Instances.cpp) if base and override differ | `GraphTests`; inspect parameter-only apply and reopen in the editor. |
| Sky, lighting or post-processing looks wrong | [`LightingPass`, `OutputPass`](../src/renderer/passes/standardPasses.cpp) | [astronomical sky](../src/renderer/astronomicalSky.h) if time or orientation changed | Matched exposure/time/weather views and a replay capture. |

## Validation and release

Minimum [validation and delivery](workflows/validation-release.md). Preserve private inputs and adapter serialization. Open [GPU execution](contracts/gpu-execution.md) for queue or timestamp symptoms.

| Task | Start at source | Follow if needed | Validate |
| --- | --- | --- | --- |
| Investigate performance regression | [`Profiler`](../src/core/profiler.h), [`EditorApp::dumpProfileReport`](../src/editor/editorApp.cpp) | [GPU timestamps](../src/rhi/device/gpuTimestampProfiler.cpp) for GPU gap/stall | Match adapter, release build, scene, settings, route and residency state. |
| Confirm a GPU test really executed | [native CTest registrations](../cmake/NativeDX12.cmake), [CUDA registrations](../CMakeLists.txt) | [CI](../.github/workflows/ci.yml) when evaluating hosted evidence | Inspect adapter, skips and result log. |
| Replay a terrain defect | [`traceReplay.cpp`](../src/editor/traceReplay.cpp), [residency script](../tools/residency_replay.py) | [backend map](backends/terrain-compute.md) if result depends on path | Record cold/converged run state and same camera route. |
| Investigate portable editor startup | Select the [package profile](workflows/validation-release.md#release-and-package-routes). Foundry [validator](../scripts/validate_editor.ps1); integrated [`qualify_release.launch`](../tools/qualify_release.py); stock payload [`assemble`, `seal`](../tools/distribution.py) | [backend launcher](../src/editor/backendLauncher.cpp) if runtime opens wrong binary | Smoke-test a fresh extraction and verify manifest, hashes and visible frames. |
| Find native coverage for a new check | [`NativeVoxelContracts`](../cmake/NativeDX12.cmake) and [tests/dxcompute](../tests/dxcompute) | [CUDA suites](../tests/suites) for shared concepts and CUDA-specific fixtures | Use `ctest -N` then run the chosen label or test explicitly. |
