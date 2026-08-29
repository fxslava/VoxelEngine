# 10 — Open architectural questions

Questions whose answers change what gets built next. Each states what would settle it.

## Q1. Why is the wave-size cliff at 32?

`maxChunksPerWave = 32` measures 38 ms total GPU / 2.0 ms worst batch; 16 and 64 both
measure ~120–128 ms / 80 ms. Non-monotonic, reproduced across runs, **mechanism unknown**.

Candidate explanations, none tested: occupancy/register pressure in
`extract_mc_cells_batched_kernel` (one block per chunk, 16x16 threads); the shared cell
arena's working set crossing L2; divergence in `mcOwnerOf`'s per-cell binary search over
`cellBase` as `chunkCount` grows (`mc.cu:574-583`); or the scan's recursion depth
changing.

**Settles it:** a Nsight Compute capture of one wave at 16 / 32 / 64. Until then, treat 32
as card-specific and do not port it.

## Q2. Is C1 (the unfenced streamer stream) observable, and what is the right fix?

Three shapes are available:

1. Add `waitOnSyncFence` on the streamer stream and record an event into the extract
   stream — i.e. fold it into the existing chain. Cheapest, and consistent with what
   `fenceInto` already does for geometry.
2. Move the streamer's GPU work onto the geometry stream entirely. Simplest to reason
   about; costs the priority separation the streamer was given.
3. Declare the streamer an *injector* under governing rule 1 — it may not fault pages in
   at all, only file tickets — and let Phase 3 do all residency. Most aligned with the
   roadmap; largest change.

**Settles it:** whether the streamer's fault-in path is meant to survive the four-phase
migration at all. That is a design decision, not a measurement.

## Q3. Does the packet waterfall have a future, or is it superseded?

Two full storage hierarchies exist. The sector hierarchy carries baked layers and is
actively used; the packet hierarchy has real async I/O and a real VRAM ring, but nothing
writes density into it (C2). The sector path meanwhile takes its demand reads **inline on
the tick thread** — the one thing the packet path already solved.

Options: (a) route sector reads through `PacketIoThreadPool` and keep both; (b) revive the
packet path as the durable tier by implementing the `AutonomousBrushManager`; (c) delete
the packet hierarchy and give the sector path its own I/O workers.

**Settles it:** whether continuous sculpting (the ABM) is on the roadmap for real. If it
is, (b). If not, (c) removes ~2 kLOC and one whole mental model.

> **ANSWERED 2026-08-29 — see [12-sector-io-migration.md](12-sector-io-migration.md).**
> The ABM is confirmed for implementation, so the packet hierarchy is not deletable and (c)
> is off the table. The chosen shape is **(a) plus (b)**: extract the pool's transport
> behind an `IBlobSource` so sector reads and packet reads share the same workers, which is
> a precondition for (b) rather than an alternative to it.
>
> Two measurements from that document qualify the answer. `Waterfall::update` costs
> **1.22–1.79 ms/frame** to move payloads nothing consumes, which strengthens the case for
> reusing the pool rather than standing up a third I/O path. But inline sector reads
> measured **0.21 per frame with zero deferrals** on the profiled route — so the migration
> is a robustness and worst-case-latency change, not a throughput one, and it must not be
> justified as the latter.

## Q4. What is the plan for an actually unbounded world?

`PageKey` is coordinate-keyed and correct. Everything it indexes — the fine page table,
11 coarse page tables, `macroIndex`, `inGrid`, `MeshResolution`'s records — is a dense
grid. The roadmap names "spatial hash page table" as the next step.

**Sub-questions that need answering together:** does the hash replace the *host* table
only, or the device table too (the kernels index it directly)? What happens to
`macroIdx` as a compact key in `PageID` feedback, which currently packs it into 28 bits?
What replaces `collectResidentPages`'s O(records) walk?

## Q5. Can `present()`'s per-frame flush be removed, and in what order?

Removing it is the largest available performance win (P1) and the largest available
correctness risk. It currently masks C1, makes the PageID readback trivially safe, and
makes the two-buffer ping-pong sufficient.

**Proposed order, if pursued:** fix C1 → prove the PageID readback ring is fenced rather
than flushed → confirm the ping-pong needs no third buffer at one frame of latency →
then remove the flush and re-measure with paired A/B runs (P7).

## Q6. Should `core::Engine` / `DX12App` be deleted?

It is a second composition root that does not run the geometry pipeline, uses hand-rolled
fence arithmetic instead of `core::frameSyncFor`, and configures a fixed 128x20x128 world.
Keeping it costs a divergent frame loop nobody tests; deleting it costs whatever
non-editor shipping story it represents.

**Settles it:** is there a runtime target that is not the editor?

## Q7. Where does the density-page transfer budget actually go?

P5 says the density and coarse pagers do not use `GpuBitstreamCache` and re-upload every
container. `SectorDecoder`'s own staging ring is sized for this (16 MiB / 256 events,
after a measured 2615-of-2893 blocking rate at four fixed slots), which suggests the
upload volume is significant.

**Settles it:** `SectorDecoder::uploadedBytes()` and `cacheHits()` per frame on a
streaming fixture, compared with the same numbers from `VoxelLayerCache`. The counters
already exist.

## Q8. Is the three-way isovalue duplication safe?

`DENSITY_ISOVALUE` (`density_csg.cuh`), `MC_ISOVALUE` (`mc.cu`) and `kDensityIsovalue`
(`rockContracts.h`) must agree, and are held together by comments rather than by a
`static_assert` — unlike the page-state sentinels, which *are* asserted across the
host/device boundary.

**Settles it:** whether a compile-time check is expressible across the PTX boundary. If
not, a test that parses the `.cuh` (the pattern already used for the cascade colour ramp
in `debug_view.hlsl`) would.

## Q9. What is the intended coarse-density filter?

Governing rule 6 requires coarse pages to be low-pass filtered, never point-sampled,
because point-sampled CSG at a coarse step aliases and the aliasing crawls at speed.

**[confirmed] — coarse fills are point-sampled today.** `CoarsePager::fillGroup`
(`coarsePager.cpp:397-436`) evaluates the CSG directly at the cascade's own
`fill.voxelStep`, with a band widened to match (`bandMetres = kDensityBandVoxels *
fill.voxelStep`). The widened band softens the transition but is not a low-pass filter
over the density the page represents. `generate_brick_mip_kernel` *does* filter, but only
within the legacy 32→16→8 chain of a **fine** page — it never touches a coarse cascade.

The roadmap lists "Filtered coarse density" under *Next*, consistent with this.

**Open part:** what the filter should be. Supersampling the CSG at `2^lod` and reducing is
the obvious answer and is `2^(3*lod)` times the evaluation cost; a mip built up from LOD0
is cheap but requires LOD0 to be resident, which is exactly what a coarse cascade exists
to avoid.

## Q10. Where should the mesh-pool sizing decision live?

`enforceGeometryBudget` takes capacity as its only input, and `collectFreeSlots` derives a
batch size from headroom / average vertices per mesh. Both are heuristics over one number.
Meanwhile `HOLES` was measured to be *not* capacity-bound (384 → 1024 MiB cut `allocFail`
70% and left holes flat), which means the pool size is tuning throughput, not correctness.

**Settles it:** what the mesh pool is actually for — bounded VRAM, or bounded compaction
cost? If the latter, the ceiling should be expressed in compaction milliseconds, not
vertices.
