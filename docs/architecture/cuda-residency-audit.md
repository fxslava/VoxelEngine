# CUDA residency audit at Wave 6.1.1

This inventory describes the paged editor with adaptive traversal enabled at
`a941b1a3b1cd6435ae03bcd191988dbcfbd70e3c`, the common base of Wave 6.3 and
`work/vista-priorities/6.2/integration`. It includes the promoted
`6ac15b858ec6067c80e18972126ed1e8cd817e69`. Line numbers refer to that
baseline throughout, including where the implementation has subsequently changed.
These are source findings. Frequencies, the first affected frame and user-visible
severity require traces from the corresponding build.

Paths below are relative to `src/`. CUDA filenames without a directory are in
`compute/svo/`. **C** denotes `compute/svo/virtualGeometryManager.cpp`,
**D** denotes `dxcompute/virtualGeometry.cpp` and **R** denotes
`dxcompute/residency.h`.

## Follow a camera request

| Stage | CUDA | Native DX12 |
| --- | --- | --- |
| Vista and occupancy | `setViewerPosition` updates Vista, handles camera cuts and sets the provider. C 616–666 converts L0 anchors to cascade units, refines using unit occupancy and expands ancestors. C 792–844 converts back to anchors for mesh demand and filters unchanged empty measurements. | D 226–275, 312–343 filters roots with `source_.occupied`, refines and expands ancestors in cascade units. Coverage uses the leaves retained before applying the minimum LOD to the expanded set. |
| Observations | C 405–430 validates IDs and converts grouped indices to anchors. C 625–630 converts them to unit keys for refinement. C 742–755 traces and clears the packet during draw extraction. | `dxcompute/renderPacket.h` 35–55 stores one packet. D 246–265 decodes units, D 375 consumes the packet after planning. |
| Selection and temperature | `vistaRenderManager.cpp` 341–360 allows an empty measurement to answer its own leaf. Only valid runs can cover children. C 762–771 stamps each draw's mesh run and existing density owner, plus the fine arena when applicable. | D 431–447 selects ready entries for leaves and cover, then R 213–219 stamps the selected units once per tick. Selection precedes GPU count and capacity decisions. A selected handle need not emit triangles. |
| Density and cascade budget | `compute/simulationEngine.cpp` 110–163 sizes one pool from the configured arena slots. Each page costs 32 KiB across all levels (`compute/memory/unifiedPagePool.h` 32–36, `svoManager.cpp` 475–489). C 897–959 expands the sampled neighborhood. `globalPageManager.cpp` 71–127 adds ancestors, filters protected keys, children, vetoes and current visibility, then matches free supply before victims. | R 22, 104–143 and D 46–61 couple each of 1,536 slots to one logical page and mesh handle. Each density payload is 33³ four-byte samples including its positive border. The same free list serves all levels. `dxcompute/density.cpp` 114–190 stages up to eight contributing owners into that payload. |
| Admission and replacement | C 961–984 estimates mesh supply in average-sized runs. C 1298–1348 separately plans physical density. `cascadeBudgetCoordinator.cpp` 200–274 rechecks parent, children and vetoes, releases and reacquires a pool slot. C 1913–1960 rechecks demand, generation and revision after asynchronous estimation. C 2133–2158 commits a paired mesh victim only on successful nonempty promotion. | R 116–189 validates unique ownership and enumerates actual free slots. The CPU ledger changes before staging. R 197–209 leaves a pending addition dirty and undrawable while a failed refresh keeps prior readiness. A victim may therefore be gone before the new payload is ready. |
| Refresh | C 487–535 compares per-store revision maxima across eight corner owners and three low faces, plus run staleness. C 1028–1051, 1388–1401 snapshots all in-grid slots for refresh. C 1443–1444 reorders the surviving batch coarse-first after selection. | D 303–311, 396–429 checks source revisions and stages ready replacements in the same slot. R 146–162 nominates hidden children for handoff. R 99–102 holds a parent through the first pending refresh. |
| Mesh allocation and compaction | `voxelRenderManager.cpp` 303–348 and `pingPongMeshCache.cpp` 29–61 allocate two shared vertex buffers, 128 MiB scratch and a handle table. C 1729–1806 launches the estimate and copies counts to pinned host buffers. C 1947–2082 allocates scratch slices, issues mesh waves, promotes, compacts and publishes. | D 76–141 budgets two vertex buffers, retaining the old pair on replacement failure. `dxcompute/mesh.cpp` 153–196 runs count, scan, capacity preflight, compaction and emission. `shaders/computeMesh.hlsl` 160–214, 258–339 chooses a level cut and writes slices. D 545–559 permits survivor vertex reuse only after the two-buffer layout stabilizes. |
| Publication and lifetime | `cascadePageOwner.cpp` 97–116 checks the old mapping on revoke. C 1178–1263 orders copies and composition before table use. `svoManager.cpp` 191–202 flushes both table copies across the flip. C 1718–1726 refreshes sampling pointers. `editor/editorVoxelWorld.cpp` 1252–1299 orders geometry after graphics and streaming, then extraction after geometry. | D 279–295 waits before reusing a frame slot. D 378–389 holds the publication gate over staging and submission. D 431–436 flips the private ledger. D 561–598 orders compute after previous graphics use and graphics after compute. D 64–73 waits for both fences before releasing replaced buffers. |

The shared PageID pass samples jittered tiles, packs desired LOD and unit index,
and deduplicates with bounded probes. The drained list is capped at 4,096 IDs and
checked against the feedback epoch (`shaders/pageid_feedback.hlsl` 55–135,
`renderer/passes/pageIdFeedbackPass.cpp` 125–193, 249–286). Observations are
requests for detail. The CUDA pager receives them with `selected=false`
(`compute/simulationEngine.cpp` 631–635). They do not heat arbitrary dependencies.

Both backends use `virtualGeometryFrame.cpp` 18–172, 187–225, 313–344.
At this baseline, additions sort by coarser level, guarantee, distance and key.
Eviction takes eligible leaves by finer level, oldest selection and key.
Both match free supply first. The shared caps are 24 camera additions and eight
refreshes per frame, further bounded by CUDA batch and dispatch capacity
(`virtualGeometryFrame.h` 11–12, C 2296–2312, `dxcompute/virtualGeometry.h` 40).
A queue candidate, a granted key, a readable payload and a drawn mesh describe
four different states.

## Violations and diagnostic checks

1. **Eviction without replacement.** C 1301–1315 retires unpaired mesh leaves
   and density leaves before testing whether any operations remain. The same
   mesh occupancy threshold controls both lifetimes. With slack, the grace
   period is 24 ticks for previously selected leaves. A never-selected leaf
   qualifies immediately (`adaptiveResidency.h` 101–103,
   `virtualGeometryFrame.h` 42–44). R 134–144 also retires cold leaves, but
   CUDA adds an independent sweep over density owners. A halo outside the next
   protected frontier can be dropped despite free density slots. Count a
   subsequent request for the same key and revision separately from a true
   exchange. Keep pins, parent chains and current demand safe.
2. **Conflicting mesh capacity signals.** C 22, 967–980 estimates free runs
   using the append cursor and normally a 90% ceiling. The governor runs above
   85% of live capacity (`virtualGeometryManager.h` 28,
   `voxelRenderManager.cpp` 500–550). A grant can enter the range targeted
   for removal on the next tick. A release lowers live usage while leaving
   the cursor unchanged (`pingPongMeshCache.cpp` 213–231, 288–300). C 2075
   compacts before C 2151 releases a victim. Reclaimable holes may therefore
   look like exhausted supply. Distinguish total live vertices, contiguous
   tail, handles, scratch, and the actual post-estimate size. Pressure promotion
   can itself compact (`pingPongMeshCache.cpp` 332–433), so count swaps
   separately from evictions.
3. **Demand accounting mixes time windows.** C 631–649 charges the smaller
   of total density ownership and the previous density request count. It
   counts historical empty measurements with live meshes when estimating
   optional capacity. `adaptiveResidency.h` 83–99, 232–263 prices each child
   as one logical slot. The CUDA stencil can require up to eleven physical
   owners before deduplication and ancestor expansion. D 240–245 instead uses
   occupied slots and completed GPU counts. Compare the union of actual
   owner keys to capacity. Never multiply every request blindly by eleven.
4. **Dropped observation on estimate deferral.** C 2237–2249 can return
   before refinement. The editor still extracts draws, and C 752–755 clears
   the observation packet. Distinguish a skipped planning tick from a
   consumed empty packet. Test delayed estimates, subsequent packet arrival,
   camera cut and world reset independently.
5. **Grant versus readiness.** The idle sweep at C 938–944 can plan missing
   mirrors even with no mesh work. Only the operation loop at C 1368–1402
   calls `fillResidency`. A successful grant alone proves no upload.
   `coarsePager.cpp` 277–288 checks the mapping, fill generation and revision.
   `densityPager.cpp` 272–297 checks the fine arena and revision. Verify
   both ownership and readiness before attributing a refill or a stale read.
   `cascadePageOwner.cpp` 102–105 records a mismatched physical mapping as
   a stamp failure. Confirm a mismatch with the counter and matching key before diagnosing stale data.
6. **Trace semantics.** C 510–515 reports a density page index on mesh
   events. It may be invalid for a retained mesh. C 775–788 enumerates
   density grants. R 40–44 reports coupled slots, and D 457–465 tags GPU
   occupancy with the producing tick. Normalize virtual keys to cascade
   units, then compare decisions at matching planning ticks. Attribute actual
   GPU work to its submission and publication. An earlier slot number or
   a later completion alone cannot establish priority divergence.

Material residency has separate feedback, staging and generation-checked LRU
tickets (`material/materialPass.h` 107–123, 151–172,
`material/atlas.h` 36–59, 141–166). Count material misses separately from
geometry evictions. Likewise, a pending terrain read or a staging limit in
`dxcompute/density.cpp` 145–184 can defer an already-funded job.

## Existing checks and their limits

The following baseline tests constrain a repair. Their scope matters when
interpreting a green suite.

| Test under `tests/suites/` | What it checks | What still needs an end-to-end check |
| --- | --- | --- |
| `test_virtual_geometry_frame.cpp` 571 and `test_mesh_budget.cpp` 84–112 | The queue spends supplied free tokens first. The governor alone retains runs under its ceiling. | Whether CUDA supplied the right number of tokens and whether a different sweep later retired the same key. |
| `test_page_residency_planner.cpp` 368, 526 | Grants and hits leave dependencies cold. A stale estimate must respect the current request and victim. | Whether the observation packet survived an estimate delay and whether physical mappings match the ledger. |
| `test_dx12_residency.cpp` 281–298 | One selected native leaf ages out on tick 125 after selection on tick 100. | Whether an independently allocated CUDA halo should ever be released on a mesh age threshold. |
| `test_ping_pong_mesh_cache.cpp` 299, 459, 569, 599 | Compaction retains live data and recycled handles reject stale owners. A failed refresh cannot masquerade as a publication. | Whether a retained draw stays valid across multiple estimate, release and compaction ticks. |

For a concrete capacity check, take 100,000 vertices of capacity and 84 live
runs of 1,000 vertices each, with the append cursor at 90,000. At floor zero
the baseline computes zero free tokens. Compacting would leave room for one
more average run even under the 85% governor. With the cursor at 84,000 and
the same live set, the baseline instead offers up to six tokens. Replaying
both layouts should isolate this accounting difference without changing
camera quality or physical budgets.

## Integration boundary

Keep the existing shared planner and the GPU estimation, mesh generation and
publication paths. The defects above can be addressed at the CUDA inputs to
the planner and at physical allocation, observation and retention boundaries.
Replacing the Vista priority resolver would leave those resource errors in place.

For Wave 6.2 compatibility, preserve priority metadata on every inherited
dependency and preserve shared admission and refresh order through filtering.
Pass the protected set through every retirement path, including the independent
mesh governor. Do not rank spatial interests in a backend adapter. Recheck
matching keys, dirty handoffs, no unintended detail loss and stable coverage
in a separate worktree at a verified feature revision. This baseline audit
does not establish cross-wave compatibility.
