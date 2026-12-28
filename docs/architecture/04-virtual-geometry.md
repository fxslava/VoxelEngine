# 04 — Virtual geometry and the meshing pipeline

## Native DX12 terrain in 0.8.3

The approved chain is Wave 8.2 `a354359` → Wave 8.2.1 `54a3777` → handoff `f8accb4` → Wave 8.3 `2d6b9e0`. The latter remains the performance reference. The integrated defaults are promoted in develop. See the [startup and package guide](../release-0.8.3.md).

The D3D12 architecture query selects the integrated profile on UMA when `ISOLITH_PROFILE=auto`. An explicit integrated or authored profile takes precedence. [VirtualGeometryManager](../../src/dxcompute/virtualGeometry.cpp) and the [terrain graphics pass](../../src/renderer/passes/indirectVoxelPass.cpp) resolve the same stride. Only native DX12 terrain is affected. Mesh assets and the CUDA render layout retain their original ABI.

| Native DX12 default | Integrated | Authored |
|---|---|---|
| Terrain vertex | 24 bytes, FP32 position and normal | 60 bytes |
| Placement | Reuse retired destination capacity, policy 2 | Exact prefix packing, policy 0 |
| Extra growth | 0% | 0% |
| Vertex count limit | Reference 60-byte capacity | Reference 60-byte capacity |
| Receiver-plane depth correction | Enabled for supported PCF taps | Disabled |

At 512 MiB reference capacity the pair holds 4,473,924 vertices per half and occupies about 204.8 MiB with stride 24. Density, scratch, upload, retired buffers and driver memory remain separate. The integrated profile still chooses the starting mesh ceiling and slot count from available memory. Reclaiming bytes does not automatically increase terrain detail.

Regional edits stage a preview before Vista plans the next update. Camera admission retains coarse prerequisites. Dirty work prioritizes active focus, halo, adjacent faces, siblings and eligible fine visible pages, retaining protected pages. Grants remain 24 camera and eight refresh with scratch and total frame limits of 32. The optional time controller is off. Dispatch width is independent of grants. Incoming jobs share a descriptor array and run in one native submission from density through classification, segmented scan, cap preflight, placement, emission and indirect publication. See [the dispatch diagrams](../w83-batching.md).

Compute waits for graphics consumption of destination t−2 before reusing that half. It reads the other half without modifying it. An unchanged body can skip copying only with valid identity across both intervening publications and matching destination range. Replacement can reuse retired storage, with exact repacking on pressure. Graphics waits for the new ready fence. The trace readback sizes its slice table from the actual allocator, including the mirror metadata for policies 1 and 2. See [the allocator proof](../w83-allocator.md) and [vertex consumers](../w83-vertices.md).

## CUDA four-phase frame

`VirtualGeometryManager::update()` (`src/compute/svo/virtualGeometryManager.cpp:1555`) is
the whole tick. It is driven from `VoxelRenderManager::updateGeometryCache()`
(`:506`), which has one caller — the editor.

```mermaid
graph TD
    START["update()<br/>gpuProfiler.collect + beginFrame<br/>m_ping->beginFrame()"]
    P1["Phase 1 — build queues<br/>buildNeeded / frame.phase1 / buildDensityNeeded"]
    P2["Phase 2 — zip the batch<br/>collectFreeSlots / matchQueues"]
    P3["Phase 3 — residency<br/>applyOperations + flipTables"]
    P4["Phase 4 — mesh<br/>meshOperations"]
    END["endFrame"]
    START --> P1 --> P2 --> P3 --> P4 --> END
```

`[confirmed]`. The rule that makes it safe is governing rule 9: **every mutation names
one phase, and nothing reads what that phase writes.** Reading and writing are separated
in *time*, not guarded by a lock — which is why there is no pin, no refcount and no
epoch on a cache page.

### Phase 1 — build queues

- `buildNeeded()` merges the three sources (feedback, vista, plugs) through one `want()`
  filter, dropping anything in `m_emptyPairs`.
- `frame.phase1(needed, ledger)`:
  - `buildAdditionQueue` — needed minus resident, sorted coarse-first.
  - `collectResidentPages` + `buildEvictionQueue` — resident minus needed, **excluding
    anything with resident children**, sorted fine-first by `lastVisibleFrame`.
- `buildDensityNeeded()` looks only `maxChunksPerBatch` deep into the addition queue and
  expands each entry into its 11-page residency neighbourhood.

`[confirmed]` — `src/compute/svo/virtualGeometryFrame.cpp:186-208`,
`virtualGeometryManager.cpp:534-641`.

### Phase 2 — zip

`matchQueues(additions, evictions, freeSlots, meshBudget, out)` pairs the i-th addition
with a free slot while any remain, then with the i-th eviction. The result is bounded by
`min(additions, freeSlots + evictions, meshBudget)`, and which of the three bound it is
recorded as `MatchBound::{Additions, Supply, Budget}` — a diagnostic that says *why* a
frame did less than it wanted. `[confirmed]` — `virtualGeometryFrame.cpp:143-180`.

`collectFreeSlots` derives a slot count from mesh-pool headroom — 90% of pool capacity
minus the active head (`kFreeSlotHeadroomPercent`) — divided by the running average
vertices per mesh (seeded at 4096), capped at `maxChunksPerBatch`. `[confirmed]` —
`:643-663`, constants at `:17-19`. Note this 90% and the capacity sweep's 85%
(`kBudgetHeadroomPercent`) are two different numbers over the same pool.

### Phase 3 — residency

```mermaid
sequenceDiagram
    participant P3 as applyOperations
    participant GPM as GlobalPageManager
    participant DP as DensityPager / CoarsePager
    participant MR as MeshResolution
    participant PP as PingPongMeshCache

    P3->>GPM: planResidency(densityNeeded)
    P3->>P3: resident census (how many are actually there)
    loop each operation, in queue order
        P3->>DP: fillResidency(chunk) - 11 neighbours, NonBlocking<br/>(spatial: a cube lookup and a 32 KiB copy, or Missing)
        alt refused
            P3->>P3: withhold - evictionsWithheld++, operation dropped
        else granted
            P3->>P3: commit to m_batch
        end
    end
    loop each COMMITTED operation
        P3->>MR: publish(vacated) - clears the run
        P3->>PP: releaseRun(macroIdx, lod, storageTag) - by identity
    end
    P3->>P3: stable_sort batch coarse-first
    P3->>P3: flipTables - SvoManager::flipPageTables(geometry stream)
```

`[confirmed]` — `virtualGeometryManager.cpp:788-876`, `:1136-1139`.

**An operation is a pair.** The addition is decided first and the eviction is conditional
on it. A victim surrendered for an addition that then refuses is a net loss of residency,
and under sustained pressure the same pair comes back every frame and loses another one —
a live-lock, not a stall. Every reason an addition can fail is checked *before* anything
is unlinked. `[confirmed]` — the comment and code at `:812-830`.

#### `fillResidency` on the spatial path

Same call, same signature, a different cost class. Both pagers are **passive readers of
the toroidal window** and `fillResidency`'s eleven neighbours cost eleven cube lookups —
three modulos and a compare each — plus one 32 KiB `cuMemcpyDtoDAsync` per hit. Nothing it
can reach opens a file, walks `TieredBitstreamStore`, dispatches `CsgEvaluator`, faults a
64-page sector, or launches `generate_brick_mip_kernel`. `StreamingManager` did all of
that, ahead of the frame, on its own stream and its own I/O threads.

⚠️ **`Missing` is a third answer and it is not a refusal.**

| answer | `refused` | what Phase 3 does |
|---|---|---|
| `AlreadyResident` / `Decoded` / `Filled` | no | commit the operation |
| `ArenaFull` / `Invalid` | **yes** | withhold: `evictionsWithheld++`, drop the operation |
| `Missing` | no | commit; the chunk is a **hole** the traversal covers with a coarser ancestor |

Treating `Missing` as a refusal would stall the whole batch on the slowest disk read in
it — which is precisely the blocking behaviour the spatial path exists to delete — and
would also re-arm the live-lock above, because the same pair would come back every frame
for as long as the read was outstanding. `[confirmed]` —
`VirtualGeometryManager::fillResidency`, `src/compute/svo/virtualGeometryManager.cpp`.

A `Missing` also takes **no page**: `makeResidentStreamed` returns before touching the
arena. Acquiring a slot for a chunk with no bytes behind it would evict something that is
resident in order to hold air. `[confirmed]` — `src/compute/svo/densityPager.cpp`.

⚠️ At LOD0 a window miss is only `Missing` **inside a baked layer's footprint**. Outside
one there is no window to wait for, so the composer runs and the answer is
`Decoded` / `Regenerated` / `Cleared` as it always was. Cascades 1..10 have no such
fallback: a miss there is always a hole.

`releaseRun` refuses to touch a handle that has already moved on: it compares both the
storage tag **and** the key the tag was handed out for. A recycled handle previously let
an evicted chunk's record read whatever took its slot. `[confirmed]` —
`PingPongMeshCache::resolveRun` / `releaseRun`, `pingPongMeshCache.cpp:594-611`.

### Phase 4 — mesh

```mermaid
graph TD
    A["dispatchEstimate()<br/>uploadLodSampling → mc_estimate_batched_kernel → DtoH into PINNED"]
    B["waitForEstimate()<br/>cuEventSynchronize — the one deliberate device wait"]
    C["appendMesh per chunk → PendingMesh (scratch reservation)"]
    D["mesh waves: extract / count / scan / generate<br/>flushMeshWave, capped by arena cells and maxChunksPerWave"]
    E["promoteScratch — DtoD copy scratch → active buffer"]
    F["sampleCompactTiming (previous frame's events)"]
    G["compactAndSwap — unconditional, every frame, swaps active/passive"]
    H["publishBatch — write MeshResolution records"]
    I["publishTable — HtoD the dirty range of the indirection table"]
    A --> B --> C --> D --> E --> F --> G --> H --> I
```

`[confirmed]` — `virtualGeometryManager.cpp:1304-1462`.

## The mesh pool

`PingPongMeshCache` owns **two** DX12 vertex buffers imported into CUDA plus a scratch
buffer and an indirection table.

```mermaid
graph LR
    SCRATCH["scratch buffer<br/>this frame's new meshes"]
    A["buffer A"]
    B["buffer B"]
    TABLE["indirection table<br/>MeshSlice[handle] = first,count"]
    SCRATCH -->|promoteScratch: DtoD memcpy| A
    A -->|compactAndSwap: compact_mesh_blocks_kernel| B
    B -->|next frame| A
    A --> TABLE
    B --> TABLE
```

Key properties, all `[confirmed]`:

- **Vertex stride is 60 bytes**, written in two places: `kVertexStride` and the shader
  input layout in `indirectVoxelPass.cpp`. There is a `static_assert` that
  `sizeof(MeshSlice) == 8` for the same reason.
- **Compaction is unconditional** — every frame, no dead-fraction threshold, no deferred
  swap. Stated rationale: a conditional compaction is a scheduling variable you must
  reason about on every frame it does *not* run. Even with nothing to move, the buffers
  still swap so the mental model holds on every frame.
  `pingPongMeshCache.cpp:437-456`.
- The **host mirror moves by the same exclusive prefix sum the device just computed**, so
  the two cannot disagree; it is kept because `sliceOf` / `resolveRun` are read on the
  host while building the draw list, and reading back off the device would stall Phase 4.
  `pingPongMeshCache.cpp:518-528`.
- A **handle is an index into a recycling pool; the key is the identity.** Both must
  match before `resolveRun` returns anything.

Measured cost, quoted from the source and **not re-verified here**: compaction is
0.4–2.3 ms/frame typically, and ~71 ms/run on `CraterLandscape` — the single largest item
on the GPU Compute lane. The price scales with what survives, not what died.

## Wave sizing, and the unexplained cliff

`VirtualGeometryConfig::maxChunksPerWave = 32`. The comment records the measurement on
`CraterLandscape` (900 frames, total GPU / worst batch):

```
uncapped  195 ms / 83 ms
64        114    / 80
32         38    /  2.0
16        128    / 80
```

32 reproduced across three runs and the others across two, so the dip is real — but **its
mechanism is not established**. `[confirmed that this is unexplained]` —
`src/compute/svo/virtualGeometryManager.h:33-44`. Treat 32 as tuned for one card and
re-measure before trusting it elsewhere. See [10](10-open-questions.md).

## The vista: a cubic clipmap

`VistaManager` produces the *guaranteed baseline* — nested cubic clipping boxes, one per
live cascade, where each cascade's cutout is exactly the box below it.

- `kVistaHalfExtentUnits = 4`, minimum 2. Two is a floor, not a taste: the containment
  proof needs `half(i) >= align(i)`, and `align(i)` is the next live cascade's unit size.
- Box boundaries are snapped to multiples of the next live cascade's unit size, so the
  hole a cascade cuts is an exact whole number of that cascade's units and cannot be a
  chunk out either way.
- The invariant under test: **the union of `(box \ hole)` over live cascades is the
  outermost box exactly, with no chunk in two of them.**

`[confirmed]` — `src/compute/svo/vistaManager.h:12-120`; `VistaTest` in
`tests/suites/test_vista_manager.cpp`. Spheres could never be seamless, which is why the
shells are cubes.

## The render traversal

`VistaRenderManager` walks the vista's units top-down and decides, per unit, what to
draw. Two modes:

| mode | behaviour |
|---|---|
| `MaxDetailWithFallback` (A) | drill to the finest cascade the screen asks for; a missing sub-node is **commanded as a plug** meshed at its own extent from the nearest coarse data, and counted as a hole until it lands |
| `SeamlessResidency` (B) | split only where the whole subtree is resident; one missing sibling holds the group coarse. No overlaps, no holes, detail arrives a frame later |

`[confirmed]` — `src/compute/svo/vistaRenderManager.h:15-30`.

The walk is **depth-bounded** (`maxDescentDepth = 4`). An unbounded walk turns one far
coarse root into `8^depth` visits. `[confirmed]` — `:110-116`.

A grouped cascade draws as **one run covering the whole group, or every member draws
finer** — the choice is all-or-nothing. Splitting on "any member can be finer" left the
members that could not go finer with nothing to draw. `[confirmed]` —
`MeshResolution::GroupSplit`, `src/compute/svo/meshResolution.h:242-252`.

## Empty has three answers

This is the distinction that most of the hole bugs came from, and it is explicit in the
code:

| answer | source | consequence |
|---|---|---|
| **AST-empty** | occupancy oracle said no geometry can be here | never requested (`culledEmpty`) |
| **meshed-empty** | the mesher ran and produced no vertices | `m_emptyPairs`, filtered by `want()` (`meshedEmpty`) |
| **missing** | nobody has an answer yet | a hole — requested, counted, plugged |

`[confirmed]` — `VistaRenderStats::{culledEmpty, meshedEmpty, holes}`,
`src/compute/svo/vistaRenderManager.h:88-100`. Collapsing any two of these has
historically cost either a hole or a re-request loop.

The meshed-empty memo is **generation-stamped**: `MeshResolution::isKnownEmptyAt(macroIdx,
generation)` compares against `VirtualGeometryManager::generationOf(macroIdx)`, and the
generation advances on every invalidation. A `BatchChunk` records the generation at
*batch* time, not publish time, because estimate and mesh are at least a tick apart and
an edit can land in between. `[confirmed]` —
`src/compute/svo/virtualGeometryManager.h:456-462, 366-370`.

## The occupancy oracle

Culling empty space is a query the traversal makes thousands of times a frame. Two forms
are bound:

- `setVistaOccupancy(box)` — for the vista's own sweep, which walks unit *coordinates*.
- `setVistaUnitOccupancy(lod, unitIdx)` — for the render traversal, which already holds
  the index. This avoids rebuilding the unit's bounds per call.

Both go through `CsgSpatialIndex`, rebuilt lazily when either `CsgTree::version()` or
`VoxelLayerRegistry::generation()` moves — a two-integer check at the head of the query.
`[confirmed]` — `src/compute/simulationEngine.cpp:380-430`.

The previous oracle recomputed `CsgTree::worldBounds()` — a union over every node — on
*every* call: 1,681 bounds x ~4,000 queries = 6.9 M unions and 72 ms a frame, to answer
one AABB test. That measurement is quoted from the source comment and was not re-run.

A separate, *sharper* probe (`setAstProbe`) counts individual primitives reaching a box,
for diagnostics only. Nothing in the frame reads it, deliberately: **a second oracle the
traversal trusted is how two cascades come to disagree about the same volume.**
