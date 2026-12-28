# Native geometry allocation and timing audit

Set `ISOLITH_VG_TRACE` to an absolute, fresh CSV path for one editor process under the slot benchmark lock. Leave it unset for normal evaluation. The trace adds timestamp queries, table and argument readbacks, calibration and file output. It requires no additional CPU fence wait. Run the analyzer on the completed capture.

~~~powershell
python -B tools/analyze_vg_allocator.py <trace.csv> --output <report-directory>
~~~

Optional `--frames FIRST LAST` selects inclusive geometry ticks after replaying the full history. The analyzer checks non-overlap, capacity, distinct slots and agreement with GPU-emitted vertex totals. It outputs per-frame `allocator.csv` and summary `allocator.json` with nearest-rank distributions. Use the same scene throughout a run.

## What was recorded

- Each row in the timing CSV spans consecutive timestamp boundaries on the native compute queue. The calibration pair converts the GPU ticks to the same steady clock as the page trace. Each frame has its own pair. Use raw ticks and frequency for elapsed time. The first interval includes density recording, even when there are no new pages. Stage times include intervening barriers and command setup. Absent dispatches have no row. Allocation covers preflight, compaction assigns offsets and writes indirect arguments, and copy_survivors moves the retained bodies. Diagnostics includes the normal counter transfer. Query resolve and the extra trace copies fall outside these spans. Do not sum concurrent graphics and compute time as wall time.
- The companion `<trace.csv>.pages.csv` pairs CPU slot owners and revisions captured at submission with the GPU slice table and actual indirect arguments. Both readbacks retire on the existing ready fence. Offsets and lengths are in 60-byte vertices. Offset 4294967295 denotes no allocation and 4294967294 a deferred run. Waiting slots own density space without a ready mesh. Their stale table contents are excluded. The previous offset is valid only for a continuous owner. Indirect draw counts describe submission before clipping and depth tests.
- A valid run occupies the larger of body and draw lengths. Hidden bodies remain allocated and only drawn runs can have transient caps. Exact packing assigns no per-run padding. The analyzer checks external holes between live intervals separately from the free tail. External fragmentation is one minus largest free span divided by total free space, zero when full. Pair bytes include both vertex buffers. Scratch bytes report the MC scan and cap scratch resource. They exclude upload rings, trace overhead, driver padding and retired buffers awaiting fences during a resize.
- Copy bytes count the body payload requested by CopySurvivors on runnable source and destination pairs. Offset changes and equal-offset copies to the opposite buffer are separate. Reuse savings count skipped survivor body bytes on two-buffer layout matches. These figures exclude cap regeneration and do not measure memory-controller traffic.

## CUDA 0.6.3 comparison

The audit uses repository revision `32ee0d81e734d3d1177e0242715d8fac9f71f3fd`. No CUDA device test was run.

- The CUDA render manager configures two mesh buffers and 128 MiB of separate scratch in [voxelRenderManager.cpp](../src/compute/svo/voxelRenderManager.cpp). The CUDA geometry manager prices logical admission using live vertices, then calls `promoteScratch` after meshing. It publishes only successful replacements. See [virtualGeometryManager.cpp](../src/compute/svo/virtualGeometryManager.cpp) and the [physical validation record](architecture/cuda-physical-validation.md).
- [PingPongMeshCache](../src/compute/svo/pingPongMeshCache.cpp) contains an outdated startup message about unconditional compaction. The actual call path appends to the active tail while the pending span fits. On pressure, it counts each replaced run once, credits shrinkage before growth, stages accepted replacements after the survivor prefix in the passive buffer and compacts survivors there. A failed stage leaves the prior publication intact. No production call to `compactAndSwap` appears at 0.6.3. The cache implementation is unchanged at `a354359`.
- Native DX12 allocates exact runs every submission by prefix scan, independent of free-list size classes. Hidden ancestors, transient caps and deferred bodies matter when comparing footprints. A change to CUDA-style tail writes would require queue-safe access to a resource that graphics may still be reading, plus revision-safe publication and validation of every indirect range.

## Offline alternatives

The append replay preserves the observed admitted set and capacity. It retains equal-length, equal-revision survivors, replacing capped runs on non-reuse frames because face masks can change without a length change. New and replaced runs append at the cursor. Exhausting the contiguous tail packs retained runs into the passive buffer. The report separates replacement payload, copied survivors, dead space and swap count. This model excludes scratch limits, implementation cost, concurrent queue constraints and scheduling feedback. It does not predict speedup.

The independent size-class estimate rounds each run to the smallest of the 45 [MeshBlockAllocator](../src/compute/memory/meshBlockAllocator.cpp) classes. It reports internal padding and over-capacity frames with ideal slot availability. Runs beyond 131,072 vertices are counted separately and cannot use this class set. Actual free-list fragmentation or a larger substitute class can only increase the cost. This is a feasibility bound for an alternative allocator.
