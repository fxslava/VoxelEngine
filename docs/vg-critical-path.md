# Native DX12 sculpting from input to terrain pixels

This map covers the CUDA-free editor at the first Wave 8.2.1 candidate `485ddad` against instrumented baseline `c63e081`. These numbers describe those two builds only. The later height-tile batching change `021b40f` is outside this comparison. All source links are relative to this repository. Measurements use the Intel UHD Graphics 630, i7-8700, 1280 × 720, a fixed Canyon camera and the same 512 MiB mesh limit. They include tracing overhead.

**The first candidate reduced the delay between preview and a scheduled update near the brush. It also lengthened waits for other P0 pages.** The count and compaction passes still rewrite a large vertex payload during motion. A fast preview, a granted refresh, a nonzero draw command, a changed terrain pixel and a returned Present call each measure a different point in this pipeline.

## CPU work and private brush queues

1. [EditorApp::run and processSculptInput](../src/editor/editorApp.cpp) timestamp input and resolve the viewport and brush through the editor. [StrokeReplay::enqueue](../src/editor/input/strokeReplay.h) supplies the replay gesture through the input path. [TerrainPanel::Impl::input, Drag::push and Drag::run](../src/editor/terrainPanel.cpp) feed one pending ray to the stroke worker. A missed pick suspends the stroke with `SculptGap`. Count previews separately from held input frames.
2. Where source voxels are needed, [Sampler::sample](../src/dxcompute/terrainSampler.cpp) stages a page and records density on a private `SamplerQueue`, copies the result to readback and waits for the worker fence. This round trip is separate from the camera's resident density pool.
3. [stageHeight](../src/compute/svo/terrainHeight.cpp) and [stageVoxel](../src/compute/svo/terrainVoxel.cpp) assemble affected tiles or bricks, interpolation and filtered parents. [makeTerrainDispatch and Worker::run](../src/compute/svo/terrainDispatch.cpp) record upload, brush dispatch and output copies on a private compute queue. The worker signals a fence and waits for the result before consuming the batch. In `485ddad`, independent Clay and Smooth bricks within one dab can share a submission and readback wait, up to eight on the integrated profile. `ISOLITH_BRUSH_BATCH=1` selects the single-brick reference. Dab order, the immutable six-face Smooth halo and fractional carry matter. Height still processes individual tiles in this candidate.
4. [TerrainStore::Transaction::preview](../src/compute/svo/terrainStore.cpp) publishes the immutable preview and its revision. The footprint, sparse column stamps, halo dependencies and `previewFocus` connect changed owners to Vista demand. A preview is an in-memory transaction state. Release and durable journal commit have a separate lifetime. `TerrainPanel::awaitFramePreview` calls `Drag::awaitPreview` before geometry planning. Recording the brush on a worker therefore leaves a **CPU dependency** on the submitted preview.

## From Vista interest to a valid cover

[Dx12EditorWorld::tick](../src/editor/dx12EditorWorld.cpp) binds the current edit source and polls bake state. [VirtualGeometryManager::tick and refineCoverage](../src/dxcompute/virtualGeometry.cpp) retire the target ring slot, consume delayed feedback and invoke the shared planner.

| Stage | Work and ownership |
| --- | --- |
| Camera and materialized demand | [VistaManager::update](../src/compute/svo/vistaManager.cpp) supplies the camera set. DX12 converts anchors to cascade coordinates, filters with `Density::occupied` and budgets mandatory roots on the integrated path. [AdaptiveResidency](../src/compute/svo/adaptiveResidency.h) uses recent feedback and pressure for headroom and refinement. `expandNeededAncestors` and `applyPriorities` carry explicit demand to prerequisites. The mesh floor filters finer requests while the desired set remains available for coverage checks. |
| Plan and grants | [Residency::plan](../src/dxcompute/residency.h) drives [VirtualGeometryFrame::phase1, phase2 and takeRefresh](../src/compute/svo/virtualGeometryFrame.cpp). Up to [24 admissions and eight refreshes](../src/compute/svo/virtualGeometryFrame.h) can run per tick. New work favors priority and coarse prerequisites. Admission consumes a free slot or an eligible cold, unneeded leaf without dependent children. Refresh retains its density slot. Protected demand and handoff retention constrain eviction. |
| Apply and stage | `phase3` calls `VirtualGeometryManager::applyOperations`. After `Residency::apply` the merged jobs are stable-sorted by priority, which also orders the staging bytes and GPU job indices. `TerrainStore::holdPublication` serializes staging through submission with index swaps. It is acquired after ring retirement and released without waiting for the new GPU result. [Density::stage](../src/dxcompute/density.cpp) gathers up to eight owners including the positive corner halo under the [16 MiB terrain staging limit](../src/dxcompute/density.h). A changed source generation triggers dependency revalidation. A failed refresh can keep old data. A new incomplete page remains waiting. |
| Handoff | `flipTables` uses `selectCover` and `preserveCover`. `retainForHandoff` and `wouldRegress` protect the previous selection and reject stale substitutions. `phase4` calls `meshOperations`, checks exclusive slot ownership and builds incoming and survivor lists. Ready ancestor masks allow a complete coarser cut under pressure. Opposed face masks close cross-LOD interfaces. Neither mask proves equal revision between same-level neighbors. |

### Why a neighboring consumer can lag

Each density page has 32³ cells and 33³ samples. Changing one owner can affect the L0 consumers at the owner's coordinate or one less along each axis. A grant boundary can split those eight consumers even when the planner reports a complete cover.

Ordinary refresh order is priority, closed batch, finer LOD, previously selected, pending handoff, distance and key. In `485ddad` the integrated path can stably promote the dirty, previously selected **P0 L0** consumers of a selected L0 focus on odd epochs with at least eight lanes. [Vista decision flags](../src/compute/svo/vistaTrace.h) identify grouped candidates with bit 64. One failed staging attempt can defer the family together. Subsequent attempts can make individual progress if an owner stays unavailable or the byte ceiling prevents the group from fitting. The planner still reserves a visible coarse focus fallback when finer detail is unavailable. Every eighth epoch can spend one lane on a lower class aged at least eight epochs.

## Density and mesh compute

[VirtualGeometryManager::configureMesh and tryAllocateMesh](../src/dxcompute/virtualGeometry.cpp) manage a bounded pair of output buffers. At the measured settings each half holds 4,473,924 vertices at 60 bytes each, 536,870,880 bytes for both. The 1,536 density slots occupy another 220,796,928 bytes. Scratch, upload, readback, material and rendering resources are additional. These are allocation sizes. Summing them again with UMA process memory would double-count shared pages. Retired mesh resources must outlive both compute and graphics use.

[Density::record](../src/dxcompute/density.cpp) binds packed uploads and dispatches [Generate](../src/shaders/computeDensity.hlsl) over the incoming pages with 128 threads per group. Source sampling, procedural CSG and terrain composition feed the resident density UAV in one kernel. The camera path has no separate per-layer decode, triangle upload from the CPU or copy-queue handoff.

[Mesh::record](../src/dxcompute/mesh.cpp) issues direct dispatches of the [computeMesh.hlsl](../src/shaders/computeMesh.hlsl) kernels. These are distinct from the indirect **draws** on graphics.

| Order | Kernel and dependency |
| --- | --- |
| 1 | A density UAV barrier makes generated samples available. `Count` fuses marching-cubes classification with a 256-thread local exclusive scan. `ScanPages` combines block totals. Scratch UAV barriers order the passes. |
| 2 | `CountCaps` counts requested cross-LOD closures if masks exist. `Preflight` checks bodies, survivors and caps against capacity before publishing slices. `CountFallbackCaps` exits early on the normal path and handles the fallback cut if required. Each producer orders scratch before its consumer. |
| 3 | `Compact` computes offsets, writes the next slice table by density slot and emits `D3D12_DRAW_ARGUMENTS`. The two tables alternate. `0xffffffff` marks an empty body and `0xfffffffe` denotes deferral. No persistent size-class free list or independent indirect-command generation pass exists here. Size-class estimates in the allocator report are simulations. |
| 4 | New-table and scratch UAV barriers precede `Emit`, `EmitCaps` and `CopySurvivors`. Their vertex writes are disjoint. The latter copies retained bodies from the previous mesh half. Raw word copies change access patterns, while unchanged layouts already present in both halves can skip vertex work. A refreshed page may force unrelated survivors to move. |
| 5 | Counter UAV transitions to copy source, copies into the frame's readback slot and returns to UAV. Final UAV barriers order table, scratch, density, vertices and commands. The manager returns vertices and commands to COMMON. Optional trace copies capture the post-compaction indirect arguments before returning commands to COMMON. |

## Frame slots, queues and raster evidence

For editor input frame `f`, the measured geometry tick is `t = f + 1`. Join diagnostics to the producing tick even when mapped two frames later.

- **CPU slot reuse.** [VirtualGeometryManager::tick and inspect](../src/dxcompute/virtualGeometry.cpp) rotate [two geometry frames](../src/dxcompute/virtualGeometry.h). Before reuse the CPU checks `ready_(t−2)` and uses `SetEventOnCompletion` if needed. [Mesh](../src/dxcompute/mesh.h) has three upload/readback entries, but the manager passes only its rotating front index. [Geometry trace](../src/dxcompute/geometryTrace.h) preserves page identities and GPU proof until normal retirement.
- **Compute to graphics.** The geometry compute queue waits on `simFence(t−2)` once both slots have been used, executes density and meshing, then signals `ready_(t)`. The direct queue waits on that value before drawing. [EditorRenderer::renderScene and render](../src/editor/editorRenderer.cpp) submit the scene and UI and signal the graphics consumption fence `simFence(t)`. Queue waits need no CPU spin. Completion of compute alone does not release an in-flight graphics buffer.
- **Draw and shade.** [IndirectVoxelPass::addToGraph](../src/renderer/passes/indirectVoxelPass.cpp) uses conservative frustum tests and `ExecuteIndirect`. A nonzero command can still be culled, occluded or depth-rejected. [MaterialPass::schedule](../src/material/materialPass.h) manages virtual material work independently. [LightingPass, TAAPass and OutputPass](../src/renderer/passes/standardPasses.cpp) contribute to displayed output. The [Dx12Emitter](../src/editor/collisionDx12.cpp) collision path maintains separate physics residency.
- **Feedback.** [PageIdFeedbackPass::addToGraph and drainReadback](../src/renderer/passes/pageIdFeedbackPass.cpp) use [CSMain, CSDedupClear and CSDedup](../src/shaders/pageid_feedback.hlsl), UAV ordering and delayed, epoch-checked readback. [VoxelRenderManager](../src/dxcompute/renderPacket.h) carries observations back to planning. Optional `CSRastLod` and [RasterLodTrace::record](../src/renderer/passes/rasterLodTrace.h) capture packed per-pixel LOD and center position separately. Aligned comparisons require matching camera, epoch, resolution and jitter phase, normally 16 frames apart or one without jitter. Adjacent comparisons can include jitter. Terrain becoming background can also represent a legitimate silhouette edit. No per-pixel page revision is encoded.
- **Present.** [graphicsDevice::present](../src/rhi/device/graphicsDevice.cpp) calls DXGI Present, signals the submitted frame fence and waits for the newly acquired swap-chain slot in pipelined mode. The editor uses two back buffers. Present return can precede this frame's calibrated GPU completion. Neither endpoint measures physical scanout.

## Evidence from the first candidate

The following data come from `reports/w821/detail/{before,after}`. The suite files are `latency.json`, `latency-events.csv`, `center.csv` and `windows.csv`, plus each case's `summary.json`, `family.csv` and `allocator.json`. The corresponding raw runs live under `reports/w821/{before,after}`. Height published 110 previews. Moving Clay cut with Shift-Smooth published 105 with five intentionally suspended misses. Height had 210 presents, 207 raster observations and 191 aligned comparisons. Clay had 315, 312 and 296 respectively.

### Latency

Each cell gives P50 / P95 in milliseconds except the last row. [vg821_latency.py](../tools/vg821_latency.py) matches the center page or a covering ancestor with a nonempty GPU body and indirect command. Exact events match the preview revision. Coalesced events use a newer same-stroke revision covering that center. All credited pages in these two cases were L0. Several events can share one draw frame. Endpoints use the calibrated end of the entire GPU pass. CPU and GPU intervals overlap.

| Interval | Height baseline | Height candidate | Clay baseline | Clay candidate |
| --- | ---: | ---: | ---: | ---: |
| Input to preview | 35.3 / 66.9 | 81.0 / 86.7 | 93.1 / 103.2 | 84.7 / 94.7 |
| Preview to winning plan | 568.3 / 1163.3 | 18.3 / 115.8 | 444.9 / 987.4 | 16.6 / 116.3 |
| Input to `Render_Voxel_Shells_And_Tiles` end | 709.7 / 1294.5 | 169.5 / 257.0 | 628.9 / 1162.6 | 162.6 / 258.9 |
| Input to `Tonemap_Pass` end | 736.4 / 1328.7 | 200.0 / 275.9 | 658.4 / 1191.8 | 210.0 / 286.0 |
| Input to CPU Present return | 633.3 / 1240.3 | 110.4 / 206.4 | 575.6 / 1111.5 | 117.5 / 212.9 |
| Draw lag in frames | 6 / 12 | 0 / 1 | 4 / 9 | 0 / 1 |

Height exact / coalesced / unmatched changed from 10 / 100 / 0 to 55 / 55 / 0, with 10 to 55 distinct draw frames. Clay changed from 12 / 91 / 2 to 53 / 51 / 1, with 13 to 53 distinct frames. The Height preview regression is material even though later scheduling improved.

**Independent raster response.** Against the corresponding idle controls, the center point matched over eight pre-input frames. The first of two consecutive displacements exceeding 0.01 m occurred at frame 56 following frame 55 input in all four runs. Height displaced 0.235 m then 0.184 m in the two builds. Its first changed frame reached terrain GPU end in 334.5 then 295.5 ms, and tonemap end in 384.6 then 313.5 ms. Clay displaced 0.058 m in each build, reaching terrain GPU end in 628.9 then 559.9 ms and tonemap end in 658.4 then 587.1 ms. The Clay ray moves off center. This sample establishes a screen-space response without assigning each dab to a specific pixel.

### Service order and coverage

On baseline Height, six isolated aligned frames lost terrain pixels. Frames 83, 97, 137, 150, 162 and 175 lost 1,348, 1,943, 1,661, 1,541, 1,400 and 105 respectively. All recovered next frame. The six losses coincided exactly with L0 `(128,26,127)` ahead of `(128,27,127)`. At tick 84 the two slots 376 and 380 held revisions 30 and 17 with 9,285 and 1,695 body and draw vertices respectively. Both P0 pages were in closed batch 72 at ranks 7 and 10 across the eight-grant boundary. CPU uncovered pages stayed at zero. This implicates staggered neighbor refresh, with no per-pixel ownership proof.

Height losses fell to zero in the first candidate, and mixed focus revisions fell from 110 to one preview frame. Clay had zero losses in both runs and mixed revisions fell from 105 to two. The candidate grouped 440 members over 55 Height epochs and 288 over 53 Clay epochs without a partial grant. The two traces showed no detected protected eviction, overlapping live slice, failed allocation, lost refresh slot, revision regression or parent/child double selection. These results are specific to the Canyon camera.

**P0 tail risk.** [The family analyzer](../tools/analyze_sculpt_families.py) counts elapsed ticks of continuous P0 nomination until grant, resetting after grant or omission. A closed batch can predate promotion to P0. A grant precedes staging and GPU completion.

- Height's maximum rose from 13 to 26 ticks. Hidden L8 through L10 pages at `(0,0,0)` waited from tick 56 to 82 before dispatch at revision 28. Previously selected off-tip L0 `(126,27,127)` waited 25 ticks, granted at tick 136 at revision 82. The grouped focus candidates waited at most one tick.
- Clay's maximum rose from 13 to 17 ticks. Previously selected off-tip L0 `(119,25,126)` waited 17 ticks until tick 116 at revision 62. A moving focus can inherit an existing wait, as at L0 `(119,25,127)` with 11 ticks before tick 79.
- Unrelated hidden coarse grants ahead of waiting focus dropped from 246 to 116 in Height and 186 to 95 in Clay. These grants belonged to earlier epochs. The audit found zero same-or-newer-epoch inversions of this kind. P0 nominations in the captured families ended by ticks 180 and 178 respectively.
- Even epochs retain ordinary ordering, leaving four ordinary rounds per eight ticks with up to 32 slots before progress and fallback exceptions. The observed queues drained, but continuous movement, changing eligibility, pressure and repeated staging deferrals prevent a hard starvation guarantee. Track off-tip selected P0 waits as well as brush-center latency.

### Work remaining on the critical path

| Candidate stroke window | Mean FPS | Median CPU ms | Graphics ms | Compute ms | Survivor copy ms | Emit caps ms | Preflight ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Height 55–164 | 10.26 | 97.91 | 45.89 | 27.94 | 15.81 | 10.14 | 0.020 |
| Clay 55–159 | 9.57 | 99.89 | 46.29 | 26.80 | 13.63 | 10.94 | 0.021 |

These are window medians except mean FPS. Clay's time window includes suspended frames. Height's 880 incoming jobs during that window accompanied 15,368,215,320 bytes of survivor writes. Over the full run, candidate Height peaked at 436 resident pages and 3,795,363 required vertices and copied 21,669,416,100 survivor bytes versus 21,249,415,260 at baseline. Candidate Clay peaked at 388 resident pages and copied 20,267,739,900 bytes versus 20,266,820,820. Payload counts exclude reads and cannot establish physical DRAM bandwidth. [The allocator analysis](../tools/analyze_vg_allocator.py) distinguishes current compaction from simulated alternatives. The measured costs favor examining survivor traffic, caps and brush readback before enlarging a pool. These traced windows remain below 30 FPS.

### Repeating the offline checks

Use the raw `run.json` for command line, executable identity and trace environment. `ISOLITH_PAGE_TRACE` with `ISOLITH_DECISIONS=1` supplies planning events. `ISOLITH_VG_TRACE` supplies compute counters and its `.pages.csv` companion. `ISOLITH_VG_TIMELINE`, `ISOLITH_TRACE_INPUT` and `ISOLITH_RASTER_TRACE` supply the timing and pixel evidence. [vgTrace.h](../src/core/vgTrace.h) and [workerTimestamps.h](../src/dxcompute/workerTimestamps.h) define timing instrumentation. Keep separate output directories and retain the original captures.

```powershell
# From the repository root, with $suite the raw suite and $out a separate report directory
python tools/vg821_latency.py $suite $out
foreach ($case in 'Height', 'Clay') {
    $run = Join-Path $suite $case
    python tools/analyze_sculpt_families.py $run (Join-Path $out $case) --pages (Join-Path $run 'compute.csv.pages.csv')
}
```
