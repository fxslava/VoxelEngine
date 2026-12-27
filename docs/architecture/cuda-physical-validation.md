# Physical residency validation

The independent 6.3 history starts at a941b1a3b1cd6435ae03bcd191988dbcfbd70e3c.
The compatibility tree merges 39a218871dfca19eeaeb4b208faaafd98c1c482d from
feature/vista-priorities. Never infer baseline parity from branch names.
Keep each run's executable hash, scene, terrain, arguments and exact revision.

## What failed

1. The idle sweep discarded cold density stencil owners even with thousands
   of compatible free slots. The repeated route recreated those owners. See
   [ownership and repair](cuda-cache-ownership.md) for the initial reproduction.
2. Appending a run and then compacting every time an old slice died copied
   unrelated survivors. Pressure promotion already preflights the live set.
   Wait for an append that actually exceeds the tail. Count changes of offset
   separately from copies that preserve an offset across a buffer swap.
3. At 384 MiB the mesh target was 2,852,126 vertices. With 2,848,098 in 388
   runs, a residual 4,028 vertices rounded down to zero average runs. This
   stalled 271 candidates per tick. Allow one exact estimate while below
   target. Empty meshes can resolve without consuming a run.
4. Testing that change alone exposed the same L1 (63,12,61) admission and
   budget release every two ticks. The standalone pressure capture counted
   311 evictions of that single key. The camera partition omitted its anchor
   inside the finer cutout but L0 (126,24,122) still required the ancestor.
   Check the root descendants before deciding that a governor loss is unrelated
   to the camera. This uses the existing floor reconciliation for a lost
   dependency. It changes neither configured detail nor the shared priority
   policy. With the correction the combined run retired it once, settled at
   the same L2 as Vista alone, then had no pending requests over frames 180–399.

## A second visible symptom

The [archived S03 observations](vista-counter-audit.md) are queue, dispatch
and packet evidence. Extra diagnostics change timing. In a separate merged
ridge capture at 632bccffa0321b10e6e60f7e00ab93ceabb3d8c0, upper L0
(119,25,128) ranked 46 at tick 116. Seven new candidates arrived at tick 117,
including L0 (120,23,127) and L3 (15,2,16). The covering cut changed from
117 L0 draws to none. All 518,400 pixels went from L0 to L4. The new
candidates completed as empty and revision handoff checks held sibling
families, including L0 (120,25,126). The upper refresh dispatched at 121,
published revision 68 at 122, and entered the draw list at 128. L0 returned
to 442,455 pixels at 128. The whole run had zero mesh and density evictions.
The pixel trace identifies LOD, not which individual packet won the depth test.

Keep the Vista revision guard. The owner of shared cover selection should
test retaining a previous complete, revision-consistent cut until new
siblings have their first valid answer, including measured empties. This
requires a coverage guarantee for newly occupied regions before an old
selection can safely be reused. No alternate priority resolver or readiness
override is part of 6.3.

## Measurement protocol

Start with the command and isolated profile in cuda-cache-ownership.md. Add
ISOLITH_RASTER_TRACE set to an absolute raster.csv path in each run directory.
Use ISOLITH_DECISIONS=1 for travel and edits, 0 for stationary runs. The
diagnostic encodes mesh cascade in the terrain position tag, reads the
depth-tested result through the existing deferred ring and never feeds it
back to the scheduler. Match equal epochs, view matrices and jitter phase.
Use 1,255 presents for a stationary run to leave a 1,000-frame comparison
window after startup and allow for undrained terminal samples. Adjacent
differences include projection jitter. A missing comparison is not zero.

* Travel uses 540 frames and tools/canyon_residency.json.
* Ridge uses 315 frames, camera -166.0156 517 4.94, pitch 1.45, pivot 30,
  --exercise-clay 0 10 --exercise-stroke ridge --sculpt-start 55.
* Pressure uses 680 frames, a disposable scene with meshCacheBudgetMB 384,
  the default Canyon camera, --exercise-clay 0 10 --exercise-stroke mixed
  --sculpt-start 420. Other cases use 1,024 MiB. Keep 6,144 density slots
  across all four CUDA variants. Native DX12 has coupled slots and serves
  as a separate reference.

Supply run.json with revision, binary, backend (cu or dx), scene and terrain
hashes, args as a command string and decisions as 0 or 1. Run from the repo.

~~~text
python -B tools/compare_residency_pools.py travel.json base vista cuda combined
python -B tools/compare_residency_pools.py pressure.json cuda combined --quiet-range 180 399
python -B tools/compare_residency_pools.py still.json cuda combined --tail 1000
python -B tools/check_cuda_residency.py combined/events.csv --frames 1255 --stationary
python -B tools/residency_timeline.py travel.html base vista cuda combined
~~~

Queue rows include request and dirtyNeed. Return rows occur between an
observed retirement and the next add or refresh publication. Unresolved
nominations and repeated returned keys are separate. See peaks for the
largest per-key counts. Slots record physical grants. Fills count work on
actual owners. Equal key and revision is a repeat proxy, not a byte hash.
A repeated bake can be required after a legitimate capacity exchange.
Table events are changes to the host publication mirror. Offset changes
and handle reassignment measure different effects. Storage handles and
table indices are not world coordinates. Missing material activity on
Canyon cannot establish atlas behavior under load.

The traffic section groups successful driver copy payloads, requested
kernel copy bytes, CPU durations inside waits and separate not-ready
polls by resource. Table includes mesh slices and density mappings.
Staging includes upload rings and compressed packets. GPU execution
time, full device bandwidth and hardware stall cycles are not measured.
The capture itself adds costs. Use decision traces for correctness,
not interactive latency benchmarking.
