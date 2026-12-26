# Wave 5 independent architecture audit

The baseline is `226a1cc` on `wave4.1/integration`. File and symbol references below describe that revision. Use `git show 226a1cc:src/compute/svo/virtualGeometryManager.cpp` to inspect it after integration. The scope is the original EditorApp and its two real-time virtual geometry paths, including their diagnostic and regression routes. A code path's existence does not establish how often it ran.

## Before integration

```mermaid
flowchart TD
    View[Editor camera] --> V[VistaManager nested cubes]
    G[GBuffer world position] --> P[PageIdFeedbackPass + pageid_feedback.hlsl]
    P --> R[Deduplicated desired IDs via fenced ring]
    R --> CU[VoxelRenderManager submitPageVisibility]
    R --> DX[DX renderPacket observations]
    CU --> H[DensityPager + MeshResolution heat]
    CU --> CA[CUDA adaptive splits after planning]
    DX --> DA[DX adaptive leaves before planning]
    V --> CA
    V --> DA
    CA --> CV[VistaRenderManager siblings, covers and plugs]
    CV -->|next update| CM[VirtualGeometryFrame over anchored mesh runs]
    CM --> CD[GlobalPageManager density zip with halo and parents]
    H --> CD
    H --> CM
    CD --> CP[DensityPager + CoarsePager, flip tables]
    CP --> CE[CUDA MC estimate, pinned counts and completion event]
    CE -->|later tick| CB[Host sizing, GPU bake, scratch promotion and compaction]
    CB --> CV
    CV --> CC[Indirect commands]
    DA --> DD[VirtualGeometryFrame over DX coupled slots and parents]
    DD --> DT[Residency stage, flip, select cover and heat]
    DT --> DG[GPU density, count, caps, capacity cut, compact and emit]
    DG -->|delayed counters| DD
    DG --> DC[Indirect commands]
    DC --> G
    CC --> G
    A[TerrainPanel rays] --> B[Private authoring and TerrainStore view publication]
    B -->|revision query| CM
    B -->|revision query| DD
    B --> J[Stroke journal commit or rollback]
```

A PageID identifies the level desired at a sampled world position. It cannot certify which mesh produced that pixel. Likewise, a CPU draw selection may be replaced by a coarser GPU draw or have no triangles. These distinctions matter for both heat and latency.

## Violation inventory and checks

| ID | Baseline source and behavior | Consequence and verification |
|---|---|---|
| 01 | `compute/svo/vistaManager.cpp` builds whole nested cubes. CUDA installs occupancy functions in `compute/simulationEngine.cpp` and uses a live mask. DX filters roots a second time with `source_.occupied` in `dxcompute/virtualGeometry.cpp::tick`. | Divergent root membership precedes any feedback. Compare normalized root sets at the first sweep and after a source change. Distinguish conservative false positives from holes. |
| 02 | `shaders/pageid_feedback.hlsl::DesiredLodFor` and `renderer/passes/pageIdFeedbackPass.cpp` are shared. CUDA extraction fills distance bands from the extraction config. `dxcompute/renderPacket.h::setFeedbackEye` reconstructs them locally. | A change on one side silently changes raw PageIDs. Test band edges and grouped index decoding, including the last partial group. |
| 03 | The feedback pass copies the unique list and checks a per-slot epoch. CUDA also copies the entire tile grid for the screen picker. CUDA `wantsPageVisibility` follows a sink, even in Vista-only mode. DX follows an enable bit. | Extra readback and different behavior on disable. Separate picker demand from policy demand. Do not remove the picker copy without proving the consumer is idle. |
| 04 | CUDA `setViewerPosition` tests integer camera-cell deltas and clears the traversal on any cell change. DX `refineCoverage` tests world-space displacement. Both retain the last observations until a drain or reset. | Boundary cuts can disagree. A skipped drain can let the same sample count as another observation. Check source epoch, zero-hit drains and cut recovery independently. |
| 05 | `VoxelRenderManager::submitPageVisibility` sends desired IDs independently to the pager, mesh records and split selector. `DensityPager::notePageVisibility` stamps exact requested levels. `MeshResolution::setVisibleChunks` collapses levels to one anchor and one age. DX `flipTables` stamps its selected fallback set. | A cold run may inherit a sibling's age. A drawn parent can stay cold. Compare selected keys to actual ledger stamps, including unmet child requests and cold ancestors. |
| 06 | CUDA `tickDensityPaging` advances the coordinator before planning, after the previous renderer feedback drain. `GlobalPageManager::planResidency` protects current-tick stamps and the density batch. `buildDensityNeeded` sweeps retained draws only during idle admission. | A previous frame's stamp is no current-tick veto. Demand protection and visibility age must be independent. Check the first victim under simultaneous streaming and refresh. |
| 07 | CUDA `buildNeeded` disables the raw feedback branch in adaptive mode. `feedbackChunks` only counts that branch. DX reports received IDs. | A zero CUDA panel counter can coexist with active splits. Track received IDs, accepted families, missing requests and draw LODs separately. |
| 08 | CUDA `selectAdaptiveSplits` estimates optional runs from mean mesh size and mandatory nonempty roots. DX `refineCoverage` charges expanded dependencies and slots, then scales by delayed GPU demand. CUDA discounts idle full density. DX counts every cached slot. | Shared `AdaptiveResidency` receives different loads and allowances. Compare split sets with identical roots, hits, focal length, floor and effective budgets. |
| 09 | CUDA `buildVistaRenderList` runs after the update. The next update uses its plugs and dependencies. Moving to a new cell can clear them first. DX consumes current leaves, expands ancestors, then plans. CUDA keeps a bounded missing-child list and asks one level at a time. | Stale or repeatedly discarded detail demand can hide behind a nonempty root image. Check stationary convergence and repeated shell crossings separately. |
| 10 | Both use `virtualGeometryFrame.cpp` for coarse-first additions and fine/oldest leaf victims. CUDA has two matches, first anchored mesh runs and then density with zero distances via `GlobalPageManager`. DX has one match. DX `Residency::plan` additionally retires unmatched cold leaves even with free space. | Unequal churn is possible at identical motion. Separate pressure-funded displacements, proactive retirement, mesh drops and density grants. Verify free capacity before naming a leak or freeze. |
| 11 | CUDA `VoxelRenderManager::meshCacheConfigFor` interprets engine `meshPoolMB` per buffer. DX `tryAllocateMesh` divides scene `meshCacheBudgetMB` between both buffers. CUDA uses 32³ bytes per density slot. DX stores 33³ floats. | Equal scene settings do not guarantee equal GPU limits. Record both buffer capacities, effective slot counts and bytes. Equal logical slots is a separate experiment from equal bytes. |
| 12 | CUDA `collectFreeSlots` normally uses 90% of active headroom, while the independent renderer governor targets 85% and is gated by visible record count. DX applies a GPU-wide cutoff, then `inspect` can retire all finer levels after two submissions. | Allocation and removal can fight each other. An earlier pressure sample can discard intervening work. Track capacity, mandatory floor, holes and attained detail through recovery. |
| 13 | CUDA `MeshResolution::enforceBudget` and `memory/meshBudget.cpp` implement a second loss-per-vertex policy using anchor visibility. DX `computeMesh.hlsl` can substitute complete ancestor levels after host selection. | Actual coverage can differ despite equal planner ranking. The governor must protect the last backing run across anchors. Check post-selection overflow and actual rendered images. |
| 14 | CUDA `DensityPager` / `CoarsePager` fill independently owned samples plus eight positive owners including self and three low faces. DX stages positive halos from source. CUDA meshes can outlive density. DX slots bind the two lifetimes. | Different physical layouts legitimately produce different page counts. Verify content revisions across every contributing sample. A stale retained mesh cannot authorize a density allocation. |
| 15 | CUDA `dispatchEstimate` launches a count kernel and copies two pinned arrays to the host. A busy `m_estimateDone` returns from `update` before new planning. `finishEstimate` validates later, issues extract/count/scan/generate and compacts after a batch. DX performs prefix sizing and emission on GPU. | The CUDA path has a cross-frame dependency even with no blocking API. Measure rejected estimates and completion lag. Count a device idle gap only from physical intervals. |
| 16 | CUDA extraction does both `MeshResolution::buildDrawLists` and the Vista traversal. Only Vista emits cached commands. `extractSmoothMesh` remains reachable when no cached mesh exists and includes synchronous stream readbacks. DX has a two-buffer stable-layout reuse check. | Audit duplicate CPU traversal and bootstrap stalls. Preserve debug counters and missing-cache behavior until replacements are tested. The smooth branch uses the GPU. Its presence does not establish a CPU fallback. |
| 17 | CUDA `EditorVoxelWorld` orders streaming, main, extraction and geometry streams with graphics fences. DX waits for prior use of a compute ring slot, reads counters and submits a compute-to-graphics wait. DX holds a publication gate across staging and mesh submission. CUDA validates on completion under a publication gate. | Queue waits for shared resource reuse protect correctness. Distinguish host fence waits, GPU queue dependencies and writer contention. Avoid adding readbacks to measure them. |
| 18 | DX `computeMesh.hlsl` emits explicit cross-LOD caps with a second pressure pass. CUDA uses MC and source halos without that same cap path. | The recorded Mountain line remains a visual gate. A selected ancestor and a zero traversal-hole count cannot prove watertight geometry. |
| 19 | `editor/terrainPanel.cpp` already contains common virtual terrain UI and worker logic. Its input gate is `begin || moved`. Worker batching and interpolation precede publication. Legacy backend controls elsewhere must not own a competing stroke. | A held stationary pointer produces no further ordinary samples. Verify per-frame hits, queue pressure, continuous time strength, discrete stamping and mode parity in EditorApp. |
| 20 | `TerrainStore` publishes a logical view and supports rollback and final history. DX refresh planning can promote a queued tip. CUDA uses remaining dispatch capacity and anchored keys. Their approval points differ. | Dirty work must stay deduplicated and schedulable during admission. Never compare a fine tip directly to a coarse anchor. Reject superseded publications and track actual slot continuity. Test cancel, undo/redo and restart. |
| 21 | `editor/editorVoxelWorld.cpp::queryDensityArenaMetrics` takes global-looking occupancy and evictions from the fine arena and adds separate coarse statistics. Slot views concatenate per-cascade data with different tick sources. DX reports the coupled ledger. | The CUDA display alone cannot establish global pressure or identity. Compare physical bindings and ages against the coordinator. |
| 22 | `tools/analyze_wave41.py` counts CUDA mesh `add/evict` separately from `densityAdd/densityEvict`. DX `add/evict` means coupled grants and releases. Present-based latency uses selected keys. | Comparing reload totals alone mixes populations. Present return is a software endpoint. Verify pixel changes and convergence independently. |
| 23 | `tests/suites/test_offline_voxelizer.cpp` and `test_terrain_isolation.cpp` compare control and edit within their respective backend. They use distinct fixtures. | Both passing establishes isolation on those inputs only. Add a matched ledger replay without weakening either existing test. |
| 24 | The terrain page cache is bounded separately from index metadata, pending work, stroke history, recovery files and journal growth. | A page-cache limit does not bound total RAM or disk. Verify long-running reclamation and failure behavior before claiming a storage bound. |

## Why zero reloads was inconclusive

The [Wave 4.1 report](wave4.1.md#measured-routes) recorded CUDA travel maxima of 3,196 out of 6,144 density slots and 5,557,869 out of 5,704,253 governed vertices. The same report counted 787 mesh additions and zero mesh evictions, while the DX run used a smaller physical mesh budget and proactively retired cold leaves. Without an eviction there can be no reload by that definition. The low density occupancy permits a no-eviction run. It does not explain the detail level, the missing coverage at camera cuts, or the interactive frame rate. The [previous coverage results](wave4.1.md#isolation-coverage-and-persistence) include 63 uncovered CUDA requests at a cut. These are historical observations, independent of the Wave 5 test outcomes.

## Reproducing the independent checks

1. Build the CUDA test target and run `CudaAlgoTests.exe --gtest_filter=Wave5Parity.MatchedDensityDecisions1537`. This is a device-free test of the actual CUDA global planner and DX ledger. It supplies identical keys and visibility over 1,537 frames, fixes a shared L1 dependency frontier, retains warm leaves and limits both arms to 24 grants per step. It checks ordered matches, residency, heat, parent closure, unique slots, pressure eviction and final fine coverage. DX receives dirty retained keys while the CUDA density planner receives no edit input. The test does not execute CUDA refresh kernels, rasterization, GPU fallback, or the default DX idle-retirement policy.
2. Keep the two original 1,537-frame renderer/authoring isolation fixtures. Their baselines and failure criteria are unchanged.
3. For paired EditorApp runs set `ISOLITH_DECISIONS=1` and a separate `ISOLITH_PAGE_TRACE` CSV path per process. Use the same scene, camera, projection, frame count and budgets. Disable full snapshots for performance measurement. Run `python -B tools/compare_wave5.py cu/events.csv dx/events.csv comparison` and `python -B tools/test_compare_wave5.py`. The output contains per-Present counts and first differing logical keys by stage. The optional `--strict` exit also rejects any set or age difference. Without it, local violations and incomplete pairing still fail the check.
4. Compare `root`, `feedback`, `split`, then `need` and `request` before interpreting allocations. Inspect each first divergence against the source sequence above. A difference between unmatched input sets cannot establish a policy defect. A CUDA in-flight estimate may skip planning. The DX vertex count carries its producing tick. Draw LODs are CPU selections, and the density bytes column is occupied payload only. The coverage denominators differ between roots and requested leaves.
5. The analyzer compares temperatures as age relative to each coordinator's own tick. A zero stamp means never visible. It checks heat against resident selected keys, unique in-range slots, bounded vertex counts, repeated refreshes and retained binding identity. Physical IDs need only be stable within a backend. Inspect actual rendered frames separately, including shape boundaries and fine recovery, before a quality verdict.
