# GPU feedback and same-frame geological residency

The native DX12 path uses the current world-position buffer to decide what to bake before deferred shading. The CPU supplies the camera, material constants, frame number, physical capacity, strategy and page budget. It submits a fixed sequence of compute passes and indirect dispatches. The GPU owns the PageID list, pending requests, resident lookup, priority, slot selection, mixed-level jobs and publication. There is no visibility prediction or per-level CPU loop.

The baseline planner is `f02fa67f`. The policy extension in `65525d4c` keeps the same allocation, retention and publication scheme. Policy numbers here refer to `cine[4].x` in [geoPlan.hlsl](../../../src/shaders/geoPlan.hlsl). The [CPU experiments](../hierarchy/algorithm.md) use a different selector and different scheduling rules.

## Input and capacity

[MaterialPass](../../../src/material/materialPass.h) and [geoStream.inl](../../../src/material/geoStream.inl) require native wide geology, feedback shift 3, at most 524,288 physical slots, and no separate terrain ownership probe. The GPU path is enabled with `ISOLITH_GEO_GPU=1`. Its configured positive grant is limited to 16,384 jobs. Disabling decode passes a zero grant. The 512 MiB pool provides 419,328 slots with the separate FP32 height plane included. The following resources are additional to that pool.

| Resource | Layout |
| --- | --- |
| Wide feedback | 524,288 pairs of uint32 plus counters. Two hash planes of 1,048,576 words each. A transient four-word record per sampled screen tile feeds compaction. |
| Planner | 128 MiB persistent raw UAV. [Shared offsets](../../../src/shaders/geoPlan.hlsli) identify the header, slot owners and withdrawn keys. |
| Resident directory | 16-byte header and 1,048,576 rows of 16 bytes, flat addressing with shift zero. |
| Generation jobs | 16,384 records of 112 bytes. |
| Repair data | 524,288 frame stamps and as many 16-byte records, 10 MiB in total. |
| Indirect arguments | 256 bytes shared by Bake and the subsequent Detail dispatches. |

[GatherSamples and CompactSamples](../../../src/shaders/w6Feedback.hlsl) take one pixel per 1×1, 2×2, 4×4 or 8×8 tile. Full tiles cycle through every pixel in 1, 4, 16 or 64 frames respectively. Clipped tiles redistribute samples within their valid extent. A sampled terrain point requests all touched bricks for the eight trilinear taps at floor and ceil of the requested level. Sampling can omit visible regions in a given frame. Even a complete spatial cycle does not freeze geometry, jitter or the camera.

The optional workgroup table eliminates proven local duplicates. A collision falls through to the global table. Wide keys use two immutable CAS planes and the second claimant word determines who appends. Successful lanes share an append reservation using wave counts and prefix counts. No code assumes 32 or 64 lanes. Relative axes must fit signed 16 bits. The two words encode X/Z and Y/level+1. The planner recovers signed world brick coordinates using the gathering camera and grid. The GPU level is logical LOD plus four, with level zero finest and root `R = 7 + refinement`, at most 12.

## Dispatch and lifetime

The planner receives the feedback list, scratch, old directory and output jobs as `vbIdx`, `chunkId`, `materialId` and `extraData`. `cine[3]` carries one-based frame, slot count, grant and bit-preserved seed. Ordered UAV barriers separate stages on the direct queue. All planner groups have 256 threads.

| Stage | Groups | Effect |
| --- | ---: | --- |
| GPInit | 2,048 on reset | Invalidate owners and pending entries, clear stamps and previous pose. Reset also clears the public directory and repair stamps. |
| GPClear | 8,192 | Clear both planning hashes, ordinals and counters. Compare position and forward vector with the previous pose. |
| GPDirect | 2,048 | Decode current IDs and copy eligible prior misses into separate immutable source arrays. |
| GPMerge | 4,096 | Deduplicate exact world keys. Prefer the current source index and retain the minimum first-seen frame. |
| GPExpand | 4,096 | Visit winning sources in compact input order, maintain pending misses and submit projected support. |
| GPCount | 8,192 | Probe the old directory once per unique projected key, provisionally pin hits and rank misses in priority buckets. |
| GPEvict | 2,048 | Rank empty or reclaimable slots separately. |
| GPScan | 1 | Exclusive prefix sums over 1,024 counters. Compute the valid grant. |
| GPPick | 8,192 | Commit successful touch stamps and write the key and slot with matching selected rank. |
| GPCommit | 64 | Record displaced owners, replace private owners, stamp admissions and emit jobs. |

The pending table has 524,288 places. A current source reserves its input position, including holes for hits. Outstanding absent misses append after the current input count. Excess absent work drops before expansion, so the drop cannot leave half a dependency chain. This limits the useful retained capacity when current demand is large. The table stores requests, never payloads. Newly admitted requests are removed on the next resident check. A smaller grant changes which requests remain pending without resetting their timestamps.

Stationary pending work survives while `frame − lastSeen < 64`. If either squared position change or squared change of the unjittered forward vector exceeds `1e−8`, the current frame becomes the latest motion frame. Requests last observed on or before that frame instead require age below four. Stopping does not extend old flight requests. A fresh observation renews eligibility. A gap of exactly 64 frames can restart the birth time. The short expiry and two-frame eviction grace are independent. Frame numbers are transported as floats, so this design assumes increasing whole frame numbers within FP32's exact integer range and a reset on a new timeline.

## Priority and dependency closure

For a source axis `x` and scale ratio `r = 2^(level − sourceLevel)`, offer every integer from `floor(x/r)` through `ceil(x/r)`. Signed arithmetic shifts and a remainder test handle negative coordinates. The Cartesian product contains at most eight keys. Repeating the one-level operation gives exactly the same extrema by composition of integer floor and ceil division. A slot therefore needs all these ancestors, including the taps across faces, edges and corners.

The score uses the visible source brick center's distance in metres. A coarse brick shared by many requests inherits their minimum bin. No projected ancestor recomputes distance at its own center. Current roots take bin 0. For current non-roots let `d = log2(max(0.125, metres))` and `a = min(64, frame − birth)`.

| Policy | Rule |
| --- | --- |
| 0 Legacy GPU | `1 + floor(clamp(12 + 4d − a, 0, 46))`. The age discount saturates. |
| 1 ProximityFirst | Spread zero. Near sources can complete their full hierarchy ahead of farther sources. |
| 2 CoverageFirst | Spread 43. Ordinary requests at each coarser level precede all ordinary requests at the next finer level. |
| 3 MotionAdaptive | Spread `round(43 × clamp(cine[4].y / 4, 0, 1))`. Endpoints reproduce policies 1 and 2 for identical input IDs. The planner consumes the requested LOD as supplied by feedback and applies no second LOD bias. |

Policies 1–3 place active sources aged at least 64 frames in bin 1 at every non-root level. For younger sources let `s` be the spread, `n = 46 − s` and `q = clamp((d + 3)/14 − a/128, 0, 1)`. The bin at level `L < R` is

`2 + min(n − 1, floor(n × q)) + floor(s × (R − 1 − L) / (R − 1))`.

This stays within 2–47. At maximum spread the three distance tiers cannot cross a level boundary. Absent retained work, including its roots, uses bins `48 + min(15, floor((frame − lastSeen)/4))`. The final sorting bucket is `13 × bin + 12 − level`. Within a bucket atomic arrival order can differ between executions. Aging bounds the promotion period, with no deadline for service when the grant or physical capacity is insufficient.

Both merge and request tables contain 2,097,152 two-word rows and use triangular probing. A request publishes an immutable token with one compare-exchange. It encodes the source, projection level and corner, so collision resolution compares full keys without waiting for another lane to finish a multiword write. Priority only decreases by atomic minimum. An indirect offer observing an equal or better bin for the exact key can return immediately. A direct offer still marks its direct bit. Near the root, lanes with a uniform key and bin combine their offers.

**Why expansion may stop.** A winning corner covers every coarser tap of that corner. Each source quantizes distance just once. The ordinary level offset is the same for every source at that level, with no clipping of the sum. Earlier comparisons therefore cannot reverse at a coarser level. Overdue, root and retained tiers preserve the same ordering. If a source improves no corner at a level, other contributors already cover its entire remaining support at equal or better priority. The optimization depends on that ordering invariant.

**Why prefixes are safe.** Every missing parent sorts strictly before its child, either by a better bin or by coarser level within the same bin. Shared keys have one rank each. Resident support for active and retained demand is pinned. The grant is the minimum of budget, misses and available slots. Empty slots come first. Occupied slots touched this frame or in the two preceding frames are protected. Other owners sort oldest band first, then finest level. For Legacy, the lower bounds of the 14 bands are 64, 48, 32, 24, 16, 11, 10, 9, 8, 7, 6, 5, 4 and 3 frames. The subsequent budget experiments use logarithmic bands for policies 1–3. The rank is 13 minus the capped integer log₂ of age, separating ages 64–127, 128–255 and progressively older owners through 8,192 frames. The pending queue still uses the original four or 64 frames. See [measured convergence](notes.md).

Starting with an empty directory, each admission and each valid touch also stamps the entire resident ancestor closure. Thus a surviving parent always has a stamp at least as recent as its child. A protected child protects its ancestors. Among eligible victims the child must leave first, even across a partial prefix. Distinct ordinal ranks pair each selected key with exactly one slot. The proof assumes a valid prior directory and complete ordered execution of publication.

## Publication, failures and validation

[geoPublish.hlsl](../../../src/shaders/geoPublish.hlsl) derives one indirect Bake dispatch from the selected count. Each geology job computes its own payload without reading its parent. After Bake the renderer rebuilds the flat directory once from the private owner array. No public consumer probes during replacement. The repair pass walks both new and withdrawn neighborhoods, deduplicates by new slot and schedules gradients and AO in indirect chunks of at most 65,535 groups. Resource transitions make the completed results available to shading. A reset invalidates prior ownership. Incomplete coverage continues to use the renderer's fallback behavior.

Feedback uses at most 32 probes. Planning uses 64 for each scratch hash and 128 for the old flat resident lookup. A probe limit in the old directory cannot prove absence. Header byte 12 accumulates error bits for bad input or limits (1), old lookup failure (2), unsupported level (4), merge exhaustion (8), request exhaustion (16) and invalid owner level (32). Any such error forces zero admissions and discards provisional touches. Existing owners survive except on reset. Pending requests may have changed. This protects the resident hierarchy without guaranteeing that overloaded demand converges. Publication errors are detected separately after selection and have no transactional rollback.

With `ISOLITH_GEO_AUDIT=1`, `CheckMap` verifies every live slot's round trip and every immediate parent tap in the rebuilt directory, including old views. Header byte 132 reports scatter or audit errors. Other byte offsets include selected (0), unique with support (4), hits (8), direct inputs (16), supply (20), evictions (24), misses (28), direct hits (32), absent attempts (36), discarded absent requests (40), direct admissions (44), current misses with support (52), retained admissions with support (56), nominal retention (60), repairs (128) and live owners (136). Optional trace readback copies diagnostic counters and requested overlays after consumption. It does not feed PageIDs back to the planner.

Run [check_gpu_plan.py](../validation/check_gpu_plan.py) with Python for an independent CPU model. It compares early termination with complete projection, checks 44 spreads at six root levels, exercises queue expiry and varying grants, and checks parent recency and closure after random pressure and simulated failure frames. Passing `--owners <capture-root>` also measures the direct and support union of stationary production ownership samples. Those unions describe the captured workload. The CPU model does not exercise shader compilation, memory ordering or GPU scheduling. The optional live audit covers ownership and dependency integrity, while visual and coverage tests remain separate.
