# Wave 12.1 material generation and publication

## Why the historical run reached frame 77

The Wave 12 `reports/indirection/edge4` close-up used a fixed camera, a 256 MiB physical pool, 4³ chunks, 0.5 texel per pixel and 2,048 pages per frame. Its `materials.csv` reports 209,664 slots, 122,725 occupied at rest, zero feedback overflow and no need to evict. The capacity was sufficient. The frame count came from multiple effects.

| One-based frame | Observation |
| --- | --- |
| 1–2 | Local Vista bootstrap. No completed screen feedback yet. |
| 3–37 | 2,048 jobs each frame. Holes fall to zero on frame 5. |
| 16, 38 | Visible demand changes from roughly 34k to 45k and then 55k keys. The fixed camera sees an evolving surface. The geometry log shows 8, 170, 258 and 258 pages at frames 1, 30, 60 and 90. |
| 38–39 | Old demand drains with 641 and 146 jobs. The active surface at frame 38 already has 678,535 fallback pixels. |
| 40–63 | The new demand arrives two frames after gather. All 2,048 grants used again. |
| 64 | Pending count zero for the retired request list. The current surface still has 90 fallback pixels. |
| 65–78 | 316 further jobs. The exact demand sets vary with a 16-phase Halton jitter cycle in `src/rhi/dxHelper.h`. Full exact pixel coverage first occurs on frame 77 and the last two jobs arrive on frame 78. |

Raising the grant alone cannot bypass the feedback delay, stabilize incoming geometry or capture unobserved jitter phases. Under the old policy a still-missing tap stopped competing for grants when it disappeared from the latest retired screen, even if it had already been requested.

## Runtime controls

| Variable | Behavior |
| --- | --- |
| ISOLITH_GEO_BATCH | 1–65,535 geological pages per frame, or 0 to admit as much funded demand as possible. The diagnostic can produce long frames, large uploads and GPU timeout risk. |
| ISOLITH_GEO_MOVING_BATCH | Optional cap of 1–65,535 during position or direction changes. Leave unset for equal budgets. The regular budget resumes while stationary. |
| ISOLITH_GEO_RETAIN | 1 by default. Allow up to 16 feedback frames of observed missing exact taps at a continuous stationary view. Set to 0 for the previous scheduling policy. |
| ISOLITH_MATERIAL_COVERAGE | 1 enables the full-resolution post-publication inspection pass. |
| ISOLITH_MATERIAL_TRACE | Destination CSV path. Includes CPU trace overhead, in particular matching the generated keys against same-frame demand. |

Use 2,048 with retention disabled for the scheduling control. The original executable also differs in shader and editor code. The optional moving cap does not raise an already lower grant. The 2,048-page allocation still initializes each upload ring and bounds legacy decoding. Geological DX12 uploads grow on demand when the owning frame fence has retired.

## One frame through the pipeline

1. The material gather in `w6Feedback.hlsl` uses each visible terrain pixel's projected footprint, both required LODs and all trilinear support. Its 8×8 tiles optionally coalesce in 128 buckets. The wide path reserves a signed XYZ and LOD pair in two global atomic planes, with 32 probes in a table twice the list length. The 65,536 × 2^shift key list supports shift 0–3. The ±32,768 camera-relative coordinate range is signed 16-bit. Overflow includes coordinate rejection, probe exhaustion and dropping a key beyond the list limit. The separate geometry feedback pass with a 4,096-key bound does not schedule these pages.
2. The direct queue copies the feedback list to the ring. Scheduling consumes the previous submission in that ring after its normal fence, two frames later in the measured configuration. There is no synchronous wait for the current screen. Scene, source, geometry and camera checks reject stale feedback. Section clipping can further reject hidden keys.
3. `MaterialFrontier` deduplicates again, merges coarse filter dependencies and pins a deterministic funded partition. Coarse parents precede refinements. Distance and signed coordinates break ties. For large grants, partition first and sort only the selected keys. The decoded cache reserves empty owners or eligible victims. Pinned dependencies and in-flight work stay protected. A dirty page can reuse its slot. Physical slots are the pool size divided by 1,280 bytes rounded down to a multiple of 256.
4. Only after current misses fit the budget and free slots may previously observed deferred taps use spare grants. They cannot trigger replacement or displace active demand. Matching uses the existing dedup table before compaction. Storage is bounded by the physical slot count. Missing keys expire after 16 feedback frames without an observation. View discontinuities, clipping and layout changes discard prior work. There is no projection to future views.
5. The CPU writes contiguous 112-byte jobs. One 64-lane group bakes a 4³ page. The dispatch loop uses shifted raw-buffer views for nonoverlapping runs of at most 16,384 jobs. There is one upload and one pair of bake timestamps around the entire batch. Independent jobs require no intermediate queue waits or page barriers. The output transitions once after the batch. The aggregate GPU work of the diagnostic can still be expensive.
6. Ticket validation precedes index publication. After removals the CPU allocates dense chunks or spill links, deduplicates patches and clears only new chunk addresses. The chunk clear and scatter support a second dispatch dimension beyond 65,535 groups. UAV ordering separates reset, clear and scatter. The index becomes readable before detail generation. See [Wave 12 chunk ownership](w12-chunks.md).
7. Detail work deduplicates affected resident neighbors by physical slot. It reuses FP32 heights for gradients and AO, with up to 65,535 pages per detail dispatch, unchanged axial/diagonal support and radius. A pool transition orders the completed writes before inspection and lighting. The post-publication inspection checks complete filter footprints on the same frame the pages become available to lighting.

## Interpreting the material trace

Sort by material `frame`, which starts at 1. Corresponding profiler frames start at 0. Final ring flushes can retire out of order. `elapsed_us` is wall time from completion of material initialization until collection of that row at ring retirement. It includes preceding CPU and GPU work and observation lag. Use the profiler frame durations for a frame-aligned rendering interval. The `gpu_us` column times generation alone. Profile full GPU frames, publication, gather, coverage and detail separately.

- `request_keys` counts this frame's gathered keys. `exact_requests` counts direct keys from retired feedback after filtering. `requested` includes the deduplicated coarse union and admitted retained taps. `pending = requested - hits - generated`. `capacity_deficit` identifies requests outside the funded partition.
- `budget` is the effective CPU cap. `admitted` counts selected keys before reservation. `generated` counts bake jobs. `published` counts jobs whose ticket validation, index and detail commands were recorded. The trace is collected after ring retirement. Geometry fallback and missing pixels are counted separately.
- `direct_published` counts published keys directly requested by the retired list. `useful_published` counts the distinct intersection with **this same frame's** GPU requests. Divide the latter sum by elapsed seconds for immediate requested-page throughput. This excludes indirect parent utility and can include a single tap of a still-incomplete filter. It measures demand overlap. Pixel coverage measures filter completion. Neither tracks first individual shader loads.
- `feedback_frames` is the accepted ring age. `latency_sum_frames / direct_published` gives mean direct publication delay. Aggregate sums before dividing. `latency_max_frames` gives the longest direct delay that frame. The start is the first retained observation of the still-missing key, including ring latency. A camera break, a dropped request or queue expiry restarts the age. Indirect bootstrap and deferred-only jobs are outside the latency sample.
- `retained_pending` counts outstanding direct misses tracked for latency plus any still-eligible earlier taps. It overlaps `pending`. `retained_published` counts the spare grants spent on previously observed absent taps. `cpu_plan_us` measures atlas planning and reservation, excluding gather readback, publication and trace matching.

The CPU regression in [tests/w12_residency.cpp](../tests/w12_residency.cpp) covers 512, 1,024, 2,048, 4,096, 8,192 and 70,000 unrestricted admissions, two-frame feedback latency, aging, duplicate taps, expiry, discontinuity, source reset and policy disable. Its existing pressure, signed-coordinate, generation ticket and regional invalidation checks run alongside those cases.
