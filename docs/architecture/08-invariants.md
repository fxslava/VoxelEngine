# 08 — Architectural invariants

What must remain true. Each entry gives the invariant, where it is enforced, and what
breaking it has cost or would cost. Ordered roughly by blast radius.

## Sizing and addressing

**I1 — 32768 bytes is one page, one arena slot, one codec block, one packet chunk.**
Enforced by `static_assert` in `unifiedPagePool.h:31` and `coarsePageSpace.h:21`. There is
no padding buffer anywhere and there cannot be one; the Marching Cubes `+1` overlap is a
cross-chunk *read*, which is why an 11-page neighbourhood is forced resident per batched
chunk. Covered by `ChunkBoundaryPaddingTest`.

**I2 — The chunk grid is uniform in the X-derived voxel size on all three axes.**
Every kernel that places density takes one `voxelSize` and uses X's. Any world-to-chunk
conversion that divides by a per-axis size drifts from the kernel, and the drift reaches a
whole chunk row by mid-height. Nothing faults and no counter moves — the symptom is
geometry a row from where it was authored. **A cubic test world hides the entire class.**

**I3 — A `PageKey` is `(cx, cy, cz, lod)` with 20-bit signed coordinates and a 4-bit
cascade.** `SVO_MAX_LODS <= 16` is asserted twice (`pingPongMeshCache.h:157`,
`sectorSpace.h:28`). `SVO_MAX_LODS <= kPageIdMaxCascades (15)` is asserted in
`svoManager.h:82` — a cascade past that aliases onto `kPageIdNone` and the far field would
report itself as sky and never be requested.

**I4 — Page-table sentinels mean exactly what they say, on both sides.**
`svoPageIsResident(s) := s < L2_AVAILABLE`; `svoPageIsPending(s)` is exactly
`{COMPRESSED, L2_AVAILABLE}`. The device mirror in `svo_page_state.cuh` is held to the
host values by `static_assert`. `FALLBACK`, not `EMPTY`, is what a stamp overwrites.

## The four-phase frame

**I5 — Every mutation names one phase, and nothing reads what that phase writes.**
This is what makes a use-after-free on a cache page *unrepresentable* rather than
defended against. There is no pin, no refcount, no epoch, no quarantine fence. Code that
wants to mutate the cache outside its phase is wrong about which phase it belongs to, and
the fix is never a lock.

**I6 — An operation is a pair: the addition is decided first, the eviction is conditional
on it.** A victim surrendered for an addition that then refuses is a net loss of
residency, and under sustained pressure the same pair returns every frame and loses
another one — a live-lock. Enforced at `virtualGeometryManager.cpp:812-870`; measured by
`evictionsWithheld`, which is deferred work, never lost work.

**I7 — `chunksEvicted <= batchedChunks`.** Every eviction is one half of a committed
operation. Stated as an invariant in the heartbeat log, not a tendency.

**I8 — Coarse-first allocation, fine-first eviction — one law over both currencies.**
`sortAdditionQueue` sorts descending LOD *always*, before any priority; `sortEvictionQueue`
sorts ascending LOD. Neither the page coordinator nor the mesh budget governor may be
given a private ranking. The guarantee bought is 100% spatial horizon coverage: under
pressure the world goes blurry, never holey. A hole is a correctness failure and a coarse
chunk is a quality one; **the two are not tradeable.**

**I9 — A guarantee propagates upward.** `expandNeededAncestors` promotes every ancestor of
a guaranteed chunk, because an ancestor is what the puller reads while the chunk itself is
still baking.

**I10 — A page with resident children is never an eviction candidate**, and
`brokenMipChains()` must read 0. A gap in the ancestor chain is a hole no cascade above it
will fill.

## Identity and staleness

**I11 — A handle is not an identity.** Every recycling pool pairs its index with something
that survives recycling: `MeshRun` carries `storageTag` **and** `storageKey`;
`GpuBitstreamCache` records carry a monotonic `writtenAt`; `renderTargetManager` retirees
carry a queue fence value. `PingPongMeshCache::resolveRun` returns nothing unless both tag
and key match — that is what stops an evicted chunk reading whatever took its slot.

**I12 — "Baked to nothing" is stamped with the generation it was measured at.**
`isKnownEmptyAt(macroIdx, generation)` compares against `generationOf(macroIdx)`, and a
`BatchChunk` records the generation at *batch* time, not publish time — estimate and mesh
are at least a tick apart and an edit can land in between.

**I13 — Empty has three distinct answers**: AST-empty, meshed-empty, and missing.
Collapsing any two has cost either a hole or an infinite re-request loop.

**I14 — A CSG program that overflowed is not empty.** `CsgProgramBuild::overflowed` must be
checked *before* `isBaseOnly` at every site. Base-only means "nothing of this tree reaches
the box"; overflowed means "too much of it does". Reading them as the same thing deleted
the far field of every dense scene.

**I15 — A baked layer is still world.** Voxelizing destroys the primitives it baked, so a
fully baked scene has an *empty* CSG tree. `CsgSpatialIndex` is rebuilt on either
`CsgTree::version()` or `VoxelLayerRegistry::generation()` moving; a cache keyed on the
tree alone goes stale exactly when a layer lands.

**I16 — A cutter is not evidence of matter.** Counting primitives whose solid bounds reach
a box must exclude the subtrahend of a `Subtract` unless something additive is also there.
`CsgTree::addsMatter` walks consumers upward so a cutter nested under further operators is
still a cutter.

**I17 — A coarse group is judged by its span, not its corner chunk.**
`VoxelLayerDesc::overlapsChunkRange` exists because asking `covers()` about a group's
anchor judges a parent by one of eight children and drops the other seven.

## Streaming

**I18 — A sector that is not in L2 and not in the file is never queued.** Otherwise it is
re-asked every tick forever and each refusal reads as an I/O failure.

**I19 — Absence is not emptiness.** When `requestDemand` returns `false` the caller must
*not* stamp the page as a completed fill. A page of air stamped current is one the mesher
measures as empty, and a unit measured empty is covered by drawing nothing and never asked
about again — so the layer would never arrive. This is what `outWaiting` in
`CoarsePager::blendLayersInto` is for.

**I20 — A landed sector must invalidate the fills over it.** `announceLanded` →
`CoarsePager::invalidateGroupFill`. Without it a page keeps the air it was filled with.

**I21 — The render cache is a mirror, never a source.** Eviction is a pure drop; there are
no write-backs. Editing and voxelization write to the durable store and the cache finds
out by fetching. This severs eviction policy from data loss: an eviction bug is a pop-in,
not destroyed work.

**I22 — Prefetched siblings may displace only pages that are cold this frame.** A chunk
visible this frame was requested this frame, so "unrequested never costs requested" holds
exactly.

## Synchronisation

**I23 — CUDA and the graphics queue signal disjoint sets of fence values.** CUDA signals
odd, the queue even. When both signal the same value, each side's own previous signal
satisfies its wait and the handshake orders nothing at all — the draws go out alongside the
meshing and compaction they are reading. Covered device-free by `FrameSyncTest`.

**I24 — A frame that does not run its simulation half must not leave the queue waiting on
a value that will never arrive.** `withoutSimulation()` collapses the schedule while
keeping the alternation intact. Equivalently: a frame that presents without
`extractForCamera` must not advance the counter, or `present()` hangs with no log.

**I25 — Every stream that writes what the draws read must be in the handshake.**
Today main, extract and geometry are, transitively via `fenceInto` and
`bridgeExtractionToMainStream`. The `VoxelStreamer` stream is not. See
[09](09-risks-and-debt.md) C1.

**I26 — `cuMemcpy*Async` is only asynchronous if the host side is page-locked.**
A pageable destination forces the driver to drain the whole stream before returning.
Measured: 23.81 ms of a 23.84 ms `dispatchEstimate` was one readback into a `std::vector`.
The estimate's requests, both count arrays and the LOD sampling table all live in one
pinned block for this reason.

**I27 — A GPU profiler zone must bracket submissions and nothing else.** The events go
into the stream, so a zone around host work bills that work as GPU time.

## Rendering

**I28 — `GBuffer_WorldPos.w` is the sky bit, and the target must clear to 0.0.**
Clearing to the same 1.0 geometry writes makes every sky tile request the world-origin
chunk. Every writer stamps `kWorldPosGeometry`; the shader tests `worldPos.w <= 0.0f`.

**I29 — A grouped cascade draws as one run covering the whole group, or every member draws
finer.** Splitting on "any member can be finer" strands the members that cannot.

**I30 — The render traversal has exactly one occupancy oracle.** A second oracle the
traversal trusted is how two cascades come to disagree about the same volume;
`setAstProbe` is deliberately diagnostic-only and nothing in the frame reads it.

**I31 — The descent is depth-bounded.** An unbounded walk turns one far coarse root into
`8^depth` visits.

**I32 — The cascade colour ramp is one table, mirrored in two places.**
`core::kPageIdCascadeColour` and `kCascadeColour` in `debug_view.hlsl` must agree; there is
a `static_assert` that the palette does not name the nibble the no-page sentinel occupies.

## Layering

**I33 — No engine target may include an editor header.** Enforced structurally: there is
no editor entry in `cmake/ProjectSources.cmake`.

**I34 — Panels own no engine pointers.** UI reaches the engine only through
`core::EngineContext`: push status, pull a request. A config-backed startup option must
never be gated on a CLI flag.

**I35 — `ENGINE_PROFILING` is `PUBLIC` on every engine target.** `src/core/profiler.h`
expands its macros differently either way; one target with it and another without is an
ODR violation waiting for a link.

**I36 — No heavy task runs inside the render loop.** Voxelization, brush persistence,
sector encoding and layer save/load run on workers. The main thread's involvement is three
bounded acts per frame: start, sample progress, consume the result. *If a frame can be made
longer by how much work was asked for, the work is in the wrong place.*
