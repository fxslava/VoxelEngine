# Wave 8.3 geometry pool experiments

## Selection and lifetime

Startup environment variables apply only to native DX12. They never enter scene data.

| ISOLITH_VG_ALLOCATOR | Policy | Survivor behavior |
|---|---|---|
| 0 or unset | A, production prefix scan | Repack into the opposite half every tick. Skip all vertex writes only after the two-layout warmup. |
| 1 | B, passive append | Keep unchanged bodies whose destination reservation still fits body plus current caps. Append every other run above the last retained reservation. |
| 2 | C, passive capacity reuse | Also keep fitting destination reservations across changes. Emit new bodies or copy newer bodies into these ranges. |

For C, set `ISOLITH_VG_HEADROOM` to 0, 1, 2 or 4 eighths for 0%, 12.5%, 25% or 50%. The default is zero. Only a newly generated page replacing a valid, too-small destination reservation can request extra slack. The signal is slot reuse. It can include a different spatial owner under churn. All fitting reuses retain the previous reservation, so 0% still has shrink waste. B and C drop all slack and fall back to the original exact scan if the contiguous tail cannot hold the full batch. Placement cannot alter the chosen LOD cut, cap masks, draw order or visible lengths.

~~~text
graphics t−2 reads destination ── consumed(t−2) ──┐
                                                ▼
graphics t−1 reads source      compute t reads source, writes destination
                                    │     counts → preflight → cap fallback
                                    │     → reservation test → prefix + indirect
                                    │     → emit bodies / emit caps / copy missing bodies
                                    ▼
                               ready(t) ── graphics t draws destination
~~~

Both policies preserve queue waits, transitions, double buffering and deferred feedback. The old source stays read-only across both queues. The upload ring records which slots were present two ticks ago and which survived the intervening tick. Only two consecutive survivor publications can elide a body copy, and only if the destination had a valid physical body of equal length at the same final offset. Any rebake breaks identity, even with an unchanged triangle count. A different owner may reuse retired *space* under C but never its contents. A resize clears the CPU history. Partial visibility changes regenerate caps. Exact all-buffer reuse still requires the original stable-layout and fence checks.

Within Compact, a group-wide reduction computes the maximum end of retained reservations and the sum of appended capacities. Each slot appears once. Retained intervals are a subset of a disjoint, fenced destination layout. Exclusive prefixes produce disjoint new ranges above that end. On fallback every range is regenerated from exact lengths. A matching destination offset can still avoid copying its unchanged body. The GPU writes metadata and the indirect table in the same dispatch, then orders both before emit/copy. There is no intervening host readback.

## Identical-history comparison

Offline replay of 60-byte 8.2.1 traces. A counts bodies submitted for copying. B and C simulate the physical placement rule at the same per-half vertex limit, successive slot owners, visibility and incoming sequence. These are decimal GB of requested survivor payload and counts of exact fallbacks. They exclude regenerated cap and incoming body writes. No bandwidth, frame time or hardware speedup follows from this table.

| Source and route | A GB | B GB | B falls back | C 0% GB | C falls back |
|---|---:|---:|---:|---:|---:|
| before Height | 21.249 | 3.811 | 24 | 1.311 | 5 |
| patch Height | 21.684 | 3.205 | 19 | 1.161 | 4 |
| patch CaveClay | 20.679 | 2.209 | 13 | 1.006 | 2 |
| patch Clay | 20.175 | 2.389 | 16 | 0.784 | 2 |
| patch Smooth | 19.801 | 2.295 | 16 | 0.779 | 2 |
| patch Boundary | 21.381 | 3.370 | 20 | 1.289 | 5 |
| patch Empty | 11.435 | 1.877 | 11 | 1.443 | 8 |
| final CaveFlight | 12.660 | 1.671 | 10 | 1.671 | 10 |
| final Flight | 20.580 | 5.463 | 35 | 5.335 | 34 |
| final Flight256 | 8.720 | 4.265 | 54 | 4.265 | 54 |
| final Flight128 | 1.259 | 0.449 | 15 | 0.449 | 15 |
| patch Clay256 | 12.235 | 7.089 | 99 | 4.330 | 56 |

Each row is a separate workload. Pressure controls have different admitted sets. On patched Height the four C headrooms produced 2,659 / 2,560 / 2,554 / 2,551 new placements, with identical copied bytes. On Clay256 the same sweep copied 4.330 / 4.407 / 4.406 / 4.406 GB. Favor C with zero headroom for live screening. Use B to isolate continuity from capacity preservation. Prefix cost and retained holes may offset any savings. On patched Height C peaked at 79.39 MB of holes and 28.12 MB of padding at potentially different ticks.

## Alternatives screened out

**B active tail.** The CUDA [PingPongMeshCache](../src/compute/svo/pingPongMeshCache.cpp) at 0.6.3 appends from scratch to the active tail on the common path. Under pressure it credits replacements, stages accepted incoming runs behind packed survivors and promotes the passive buffer. See the [earlier audit](vg-allocation.md). The earlier single-tail model replaces capped runs on changed frames and estimated 10.46 GB of survivor copies, 22.54 GB of replacement payload and 148 compactions on patched Height. Directly writing the active DX12 resource would conflict with simultaneous input assembler reads and require a new ownership protocol or extra graphics wait. The live variants append to the retired half instead. CUDA source and scheduling are untouched.

**D, independent segments.** The feasibility model packs whole runs into 4 / 8 / 16 / 32 MiB segments, using the same total per-half vertex capacity and a final remainder. It keeps fitting reservations, appends best-fit and compacts a suitable segment with the fewest reserved vertices only under tail pressure. This costs a local copy of all retained reservations, including slack. No cross-segment migration. Failed requests retry on each subsequent tick. Even assuming immediately writable segments, patched Height had 172 / 168 / 166 / 91 incomplete ticks out of 210. Clay256 had 296 / 279 / 272 / 260 out of 315. CaveClay had none. Missing-body frames disqualify direct throughput comparisons. A real design needs per-segment fences or shadows, an indirect vertex-buffer view or per-segment draw groups per LOD, resource transitions and a migration fallback. Repeated changes across most segments can deny overlap.

**E, 45 size classes.** The [allocator](../src/compute/memory/meshBlockAllocator.cpp) supports 64 to 131,072 vertices. Replay releases missing and outgrown blocks first, retains fitting blocks, then tries an exact free block, fresh tail and larger free blocks in order. It assumes immediate reclamation and retries every missing run. On patched Height no run exceeded the maximum class, yet 3,545 requests went unserved across 172 ticks. Peak internal padding was 66.09 MB. Up to 10.97 MB of free space lay outside the largest available span. CaveClay fit with up to 57.09 MB of padding. A failure count includes retries. Never compare a partial resident set with A as equal quality.

**F, persistent bodies plus transient boundaries.** The original table stores caps immediately after each body. On patched Height 239.90 MB of survivor body payload coincided with changed cap *lengths*, out of 21.68 GB of survivor copies. The trace cannot distinguish same-length mask changes, visibility changes or isolate a neighboring LOD as the sole cause. The full survivor payload is an upper bound on body copies avoidable by perfect persistent storage. The 14.63 GB sum of cap bytes is resident cap size across ticks and includes static reuse. A separate cap stream could allow an unchanged body to remain fixed on cap growth but would need separate offsets, extra indirect commands and a bounded transient pool. B and C already avoid moving bodies when caps fit.

## Physical resources and evidence

For S density slots, M mesh jobs and V vertices per half at stride W, the original MC scan and cap scratch uses 4 × (32,897 M + 258 S + 8) bytes. At S=1,536 and M=32 this is 5,796,000 bytes. Use the actual trace scratch size for other scan formats. Density requires 33³ × 4 S bytes. Vertex pair payload is 2 V W, including holes and reservations. At 512 MiB and 60 bytes that is 536,870,880 bytes. A has two 8 S-byte tables. B and C have two 16 S-byte tables, adding 24,576 bytes at 1,536 slots. A CPU history byte per slot and the extra trace metadata are separate. Mesh page uploads take 3 × 24 S bytes, commands 2 × 16 S, mesh counters and their three readbacks 4 × 48. Geometry tracing adds command proofs, two table readbacks and timestamps. These are resource widths before alignment.

Density uploads grow per frame slot in 64 KiB increments. Sum live upload widths, all still-retired mesh pairs and any brush-private resources separately. On resize both old and new pairs must coexist through their last graphics and compute fences. Fixed histories alone lack these byte counts. UMA usage, driver padding, scene caches, G-buffer and OS residency cannot be reconstructed by summing logical traffic.

## Reproduction

Run offline after releasing the benchmark lock and ensuring no measured GPU work is active. The 8.2.1 handoff records provenance. Use the original before trace and the patch overlay for edited routes. Per-tick tables and policies.csv use bytes and page counts. D and E count failed frames and requests separately. The model assumes a fixed budget and chronological complete captures.

~~~powershell
$raw = 'C:\ISOLITH\Slots\S01\reports\w821'
$out = Join-Path 'C:\ISOLITH\Slots\S02\reports' ('replay-' + [guid]::NewGuid())
$cases = 'before/Height','patch/Height','patch/CaveClay','patch/Clay256','final/Flight128',
         'final/Flight','final/Flight256','final/CaveFlight','patch/Boundary',
         'patch/Empty','patch/Smooth','patch/Clay'
$traces = $cases | ForEach-Object { Join-Path $raw "$_/compute.csv" }
python -B tools/test_vg83_pool.py
python -B tools/vg83_pool.py @traces --output $out
~~~

For a live capture run `python -B tools/analyze_vg_allocator.py <compute.csv> --output <fresh-directory>`. It loads ISOLITH_VERTEX_BYTES from adjacent run.json or defaults to 60. Use `--stride` when needed. The extended pages CSV records copied body vertices, reserved vertices and exact pressure fallback. The analyzer checks all reservations, validates issued copy sizes and requires a matching retired owner, revision, body length and offset plus a continuous intervening survivor for every skipped body. Reservations changed counts new or altered destination intervals. Survivor offset changes compare consecutive publications, even if an existing mirror avoided the copy. Neither metric implies physical bytes transferred.
