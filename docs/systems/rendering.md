# D3D12 rendering and assets

D3D12 renders both editor backends. Terrain compute supplies mesh data and draw commands. The renderer owns the graphics pass sequence, per-frame targets and bindings, scene presentation, and capture. The editor renders the scene into a viewport texture sampled by ImGui. The stand-alone engine can use the same hybrid pipeline with a swap-chain output.

## Source map

| Code | Read for |
| --- | --- |
| [Editor renderer](../../src/editor/editorRenderer.cpp), [engine renderer](../../src/renderer/dx12Renderer.cpp) | `EditorRenderer::render`, `renderScene`, `resizeSceneTarget`, `captureViewport`; `dx12Renderer::render`. Follow command lists, graphics waits, viewport/present divergence, and resize. |
| [Hybrid pipeline](../../src/renderer/passes/hybridPipeline.h), [pipeline interface](../../src/renderer/passes/iRenderPipeline.h), [render context](../../src/renderer/passes/renderContext.h) | `HybridPipeline::buildPipeline`, `iRenderPipeline::addToGraph`, `RenderContext`. Find pass order, feature gates, per-frame matrices and binding data. |
| [Render graph](../../src/renderer/graph/renderGraph.cpp), [target pool](../../src/rhi/memory/renderTargetManager.cpp) | `renderGraph::BuilderImpl`, `compile`, `execute`, `clear`; `renderTargetManager::endFrame`, `retireAllTransients`, `flushRetired`. Diagnose pass access, missing resources, history and descriptor retirement. |
| [Geometry pass](../../src/renderer/passes/geometryPass.cpp), [terrain draw](../../src/renderer/passes/indirectVoxelPass.cpp), [native packet](../../src/dxcompute/renderPacket.h), [CUDA packet owner](../../src/compute/svo/voxelRenderManager.cpp) | `GeometryPass::addToGraph`, `IndirectVoxelPass::addToGraph`, `VoxelRenderManager`. Trace ECS draws and backend-produced terrain draw ranges into the G-buffer. |
| [Native cull](../../src/renderer/passes/pageCull.h), [feedback pass](../../src/renderer/passes/pageIdFeedbackPass.cpp), [feedback encoding](../../src/core/pageIdFeedback.h) | `PageCull::filter`, `PageIdFeedbackPass::drainReadback`, `packPageId`. Distinguish camera command filtering from visibility history for future demand. |
| [Lighting and output](../../src/renderer/passes/standardPasses.cpp), [probe/terrain lighting](../../src/renderer/terrainLighting.h), [sky](../../src/renderer/astronomicalSky.h), [cinematic effects](../../src/renderer/cinematicEffects.h) | `LightingPass::addToGraph`, `TAAPass::addToGraph`, `OutputPass::addToGraph`, `TerrainLighting`, `AstronomicalSky`, `CinematicEffects`. Start here for shadow, sky, HDR, temporal history and output symptoms. |
| [Asset manager](../../src/assets/assetManager.cpp), [scene binding](../../src/editor/editorScene.cpp), [staging](../../src/rhi/memory/stagingManager.h) | `AssetManager::loadTextureAsync`, `loadMeshAsync`, `decode`, `update`; `EditorScene::resolveAssets`, `stagingManager::submitAndWait`. Follow URI resolution, CPU decode, upload and published GPU views. |
| [Pipeline manager](../../src/rhi/pipeline/pipelineManager.cpp), [bindless registry](../../src/rhi/memory/bindlessRegistry.h), [direct queue](../../src/rhi/device/d3d12CommandQueue.cpp), [frame capture](../../src/renderer/frameCapture.h) | `PipelineManager::buildGlobalRootSignature`, `bindlessRegistry`, `d3d12CommandQueue::executeCommandList`, `waitForFence`, `FrameCapture::record`. Root slots and resource ownership, submission and capture readback. |

## Frame flow and ownership

```mermaid
flowchart LR
    S[ECS draws and terrain packet] --> G[Geometry and indirect terrain]
    G --> F[WorldPos page feedback]
    F --> D[Future terrain demand]
    G --> L[Deferred lighting and overlays]
    L --> T[Temporal and output passes]
    T --> V[Viewport texture or swap chain]
    V --> U[Editor UI and present]
```

- **Enforced.** The pipeline appends enabled passes in registration order. Graph compilation allocates graph-owned resources and emits state transitions from explicit read/write declarations in that order. Execution follows the same list. Make sure a producer is earlier than the first consumer, including when a feature gate disables a pass. Declare the actual access type for SRV, compute, depth, indirect and copy use. Manual barriers in code that runs outside the graph must agree with the imported resource state.
- **Observed.** The graph borrows imported views. `clear` returns graph-owned transients to the target pool. Named persistent targets support history. The target manager handles retirement behind graphics queue completion. Editor viewport resize flushes before releasing scene views, clears persistent state and retires transients. The device and frame slot govern command-list/reset and dynamic-buffer reuse. [GPU execution](../contracts/gpu-execution.md).
- **Observed.** Native `Dx12EditorWorld::tick` publishes a `VoxelRenderManager` packet of command and vertex-buffer bindings, LOD ranges, and optional per-command centers. Native `PageCull::filter` can compact suitable camera commands. Lighting and coverage queries can still consume full ranges. CUDA uses its own `VoxelRenderManager` implementation and graphics synchronization. [Terrain backends](../backends/terrain-compute.md).
- **Enforced.** The world-position G-buffer clears alpha to `kWorldPosNoGeometry`. Geometry writers supply their expected alpha markers. Feedback identifies sampled screen tiles in render pixels and reads compact page IDs. A feedback epoch change invalidates prior readbacks. Preserve the marker encoding, tile dimensions, completion rules and distinction from pool indices. [Spatial identity](../contracts/spatial-pages.md).
- **Observed.** Asset workers decode data; `AssetManager::update` drains upload tasks, owns the staging handoff and publishes Ready after the upload and GPU view setup. `EditorScene::resolveAssets` copies ready view metadata into ECS components. A decode success can still fail upload. Investigate URI and loader provenance before investigating a missing draw.
- **Enforced.** Asynchronous editor viewport PNG capture records a readback copy, signals a graphics fence and dispatches encoding when the fence completes. The request keeps the readback alive. The profiler resolves queries before closing the command list and records submission before collecting timestamps.

## Common changes and checks

| Change or failure | Preserve and verify |
| --- | --- |
| Add a pass or shader binding | Place it in `HybridPipeline::buildPipeline`, declare access in its graph setup and confirm shader registers agree with `PipelineManager::buildGlobalRootSignature` or the explicit local signature. Exercise the pass enabled and disabled, including resize and debug views. |
| Native terrain disappears from camera but casts shadows | Compare packet ranges, `stableCover`, view axes and command counts through `PageCull::begin` and `filter`. Shadow draws have their own coverage. Compare matched capture output before changing residency. |
| WorldPos/pick diagnostics are blank or show background pages | Trace `GeometryPass` clear, `IndirectVoxelPass` markers, feedback shader and epoch. Check actual render dimensions, including a partial tile and a non-square viewport. |
| Resize leaks descriptors, corrupts TAA or hangs | Trace `resizeSceneTarget`, persistent names, resource sizes and pool retirement. Inspect fence ordering and recoverability after minimize/restore. Use the resize suite first. |
| Graph allocation reports a dropped frame | Inspect the failing target or null import in `renderGraph::compile`. `EditorRenderer::renderScene` throws on failure, so an editor startup or session abort can follow that log. The runtime failure path has not been reproduced in this audit. |
| Asset only appears after a second reopen | Check `AssetHandle` state, asset URI lookup, completion of `update`, and `resolveAssets` for fallback view replacement. Smoke a cold private runtime with the same verified inputs. |
| Compare lighting or post-processing | Fix route, environment, material settings, exposure, temporal warm-up and capture target. Use scene-only captures for image comparisons and separate UI captures for integration review. See [shader material graphs](material-graphs.md) for graph build and parameter publication. |

## Validation routes

- `ViewportResize` exercises descriptor allocation, history resize and imported resources in [viewport fixtures](../../tests/suites/test_viewport_resize.cpp). `PageIdFeedback` and `PageIdVisualiser` cover [feedback](../../tests/suites/test_page_id_feedback.cpp). These CTest filters are in the CUDA-enabled configuration; use a native viewport smoke for native output or resize behavior.
- `NativeMeshGPU` covers native mesh output on a participating adapter. `ProbeScheduler` covers the [probe scheduling policy](../../tests/test_probe_scheduler.cpp). For lighting, cull and output changes also use a matched render capture through [validation and delivery](../workflows/validation-release.md). Confirm adapter participation and record queue and pass timings alongside any performance comparison.
