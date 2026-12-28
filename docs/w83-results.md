# Wave 8.3 · Engineering findings

**Use capacity reuse with 24-byte FP32 terrain vertices and reference admission limits on UHD 630.** This is the Evaluate preset. Keep the 60-byte exact path available via Control. Both are experimental local builds. The two device hangs described below remain unresolved.

The test machine was an Intel UHD Graphics 630, driver 31.0.101.2141, UMA, DX12 Release with CUDA disabled. All editor routes used the integrated preview at 1280 × 720, a fixed scripted camera, 1,536 density slots and eleven LODs. Both presets use a 512 MiB reference mesh budget unless stated. The smaller vertex format reduces the actual pair at equal detail. Comparisons are single runs per setting. Variation, shader startup, cold storage, host activity, temporal lighting and integrated power limits constrain interpretation.

## Main result

The fresh 8.2.1 replay used verified editor SHA-256 fc564af6abb73d8539a768ebf311e68e6ceb67055d972284c8434d7ff781b41f. It issued 21.47 GB of logical copies and measured 22.81 ms median active copy duration and 0.264 ms assigning exact offsets. Reprocessing the preserved pre-patch and patch Height traces gave 21.249 and 21.684 GB, respectively, and the patch copy median was 19.298 ms. Run variation is material.

The strongest live comparison below uses the fully traced, **no screenshot** Heightfield repeats. Select Repeat and NoShot in the gallery and timeline. Values use all complete render frames unless stated otherwise.

| Metric | Exact control | Capacity reuse + 24 B |
|---|---:|---:|
| Main frame P50 / P95 / maximum, ms | 83.31 / 114.88 / 139.46 | 52.73 / 72.28 / 103.45 |
| Input to matching terrain draw P50 / P95 / max, ms | 198.97 / 291.53 / 324.64 | 117.67 / 151.81 / 189.72 |
| Exact / coalesced changed inputs | 55 / 55 | 55 / 55 |
| Total new or refreshed pages | 1,405 | 1,409 |
| New or refreshed pages per second | 81 | 123 |
| Generated vertices / triangles per second, millions | 11.69 / 3.90 | 17.30 / 5.77 |
| Copy payload / new writes, GB | 21.522 / 12.196 | 0.465 / 4.775 |
| Median active survivor stage, ms | 31.93 | 0.17 |
| Median cap emission, ms | 9.89 | 2.73 |
| Median offset assignment, ms | 0.262 | 0.273 |
| Median full geometry queue span, ms | 45.6 | 4.6 |
| CPU submit interval P50, µs | 66.5 | 50.0 |
| Gap between instrumented compute spans P50, ms | 37.68 | 47.35 |
| Density / classify + scan + emit, µs per page | 60.31 / 100.60 | 116.63 / 88.39 |
| New or changed destination reservations | 50,482 | 2,616 |
| Consecutive survivor offset changes | 50,038 | 66,445 |
| Pair resource widths, MiB | 512.0 | 204.8 |
| Peak reported local usage, MiB | 967.4 | 660.3 |

Copy payload fell about 97.8%, with a 36.7% lower median frame interval. Some stage averages went up. In particular, density elapsed time per job includes queue contention and outliers. The two halves may retain different offsets for the same body, so more changes in consecutive draw addresses can coexist with fewer copies. The pressure fallback repacked four ticks in the combined repeat. Geometry gaps grew as the queue finished earlier. Gaps do not establish device idleness.

The profiler-only runs Clean and Fast measured 83.68 and 52.74 ms median over the editor's last 118 retained CPU samples. Control with timing and page-table tracing was 82.28 ms. Full tracing was 89.15 ms for control and 53.48 ms for the candidate over the same rolling window. These correspond to observed changes of −1.7% and +6.5% for control, and +1.4% for the fully traced candidate. There is no evidence for a negative instrumentation cost. Baseline graphics frame medians without extra tracing were 73.06 and 47.46 ms.

Max-Plus sensitivity on NoShot estimates that halving the remaining survivor stage would reduce modeled completion time by only 0.014%. Halving the combined terrain graphics pass or the lighting pass individually gives 14.81% and 14.45%. Treat these as prioritization estimates with other lags held fixed. The next useful measurements are pass-specific shading, contact shadow, GI and private sampling work.

## Isolating the changes

The fixed 64-page CSG batch emitted 400,620 vertices and 133,540 triangles. All seven widths and both indexing schemes produced matching fingerprints for the complete density output, indirect arguments and emitted vertex range. Width 1 split the work into 260 calls versus 8 at 64. Width medians ranged from 8.885 to 9.021 ms. The two whole-batch bookends measured 10.030 and 8.965 ms. This variation is wider than the spread among the numbered widths. Keep the full dispatch and avoid slice-recording overhead unless targeting a demonstrated driver constraint. Packed cell scratch reduced total test scratch from 8,487,712 to 4,817,696 bytes but ran in 9.686 ms. Flat X took 9.531 ms.

At fixed geometry, median emission in stride order 60, 48, 32, 24 and 16 bytes was 2.453, 2.129, 1.734, 1.597 and 1.523 ms. A second 60-byte run measured 2.558 ms. The 24-byte format avoids the 16-byte normal encode/decode tradeoff for a small difference in emission time. The 16-byte sample maximum normal error was 0.004946° in the test set. This is not a bound for all surfaces. Same-density and draw fingerprints and all FP32 positions matched, including a flat, packed, unequal-width test (3 and 7). The latter also matched every output vertex byte from the regular 24-byte test. No independent vertex-shader-only decode cost was captured.

The allocator screen used the same frame and shot schedule. Control, Append and Fit copied 21.899 / 3.237 / 1.166 GB, with median frames of 83.89 / 74.43 / 65.59 ms. Append and Fit repacked 19 and 4 times. The 24-byte format alone took 60.93 ms and copied 8.68 GB. The combined screen measured 53.09 ms and 0.468 GB. Screenshots produced large outliers, so use the no-shot table for interactive estimates. Heightfield mouse input uses elapsed time and asynchronous feedback. Only two ordered snapshots were identical across the captured Control and Combined Height pair. Fixed input fingerprints and identical-history offline models provide the causal checks.

On stationary MountainCaves, 106 ticks matched completely. Captures 85, 125 and 160 were RGB-identical. Flight had 181 matched ticks and Clay had 245. The matched histories and per-capture RGB differences are in each pair.json. The hardware mesh tests cover all 256 MC cases, pressure cuts and seam recovery at all five strides and all three allocators. The debug-layer density test includes filtering, layered CSG, smooth, halo, compressed bake and 360,448 samples each of reloaded journal and composed density. Native host tests passed 478 of 478. No CUDA runtime or discrete GPU was tested.


## Other workloads

The following pairs use Control and Combined with the same vertex limits, replay inputs, resolution and image capture schedule. Times are milliseconds. Images can stall the editor. An ordered match requires the same logical page snapshot on that tick.

| Replay | Main frame P50 | Input to draw P50 | Input to draw P95 | Matched ticks |
|---|---:|---:|---:|---:|
| Canyon boundary | 81.1 → 63.9 | 190.6 → 124.0 | 261.0 → 175.0 | 3 |
| Canyon Clay Build | 90.7 → 65.2 | 239.0 → 116.2 | 383.1 → 145.0 | 245 |
| Canyon Smooth | 77.3 → 64.1 | 192.0 → 126.6 | 256.5 → 172.4 | 257 |
| Canyon Clay Build, 256 MiB | 76.0 → 64.5 | 188.8 → 119.1 | 486.8 → 335.9 | 266 |
| MountainCaves Clay Build | 89.1 → 73.6 | 183.8 → 140.9 | 247.6 → 197.8 | 241 |
| MountainCaves stationary | 77.0 → 65.9 | — | — | 106 |
| MountainCaves flight | 80.1 → 73.2 | — | — | 154 |
| Canyon flight | 76.2 → 38.2 | — | — | 181 |
| Empty-cell creation | 87.1 → 62.4 | — | — | 106 |

Canyon flight medians by window were 52.9 → 33.9 during cold population, 90.0 → 38.4 outbound, 83.9 → 43.8 on return, 85.7 → 39.9 while refining and 52.1 → 33.5 after settling. The Empty route uses scripted edits and has no mouse-to-draw estimate. Both Combined voxel commands succeeded but took 1.72 and 1.36 seconds. The median hides these stalls. Comparisons with few matched ticks are especially sensitive to feedback timing.

## Capacity and scheduling

| Flight reference budget | Control ms | Equal-limit Combined ms | Actual Combined pair MiB | Full-budget Physical ms |
|---|---:|---:|---:|---:|
| 128 MiB | 34.33 | 33.59 | 51.2 | 34.68 |
| 256 MiB | 51.93 | 33.72 | 102.4 | 49.69 |

At 128 MiB all 254 logical ticks matched between Control and Combined. The median gain was small. Giving 24-byte vertices the full pair raised tick 240 drawn vertices from 859,989 to 2,114,271. The full-budget run at 256 MiB reached 3,739,983 versus 1,683,333 on control. Extra memory buys detail. Cross-budget FPS cannot establish a speedup at fixed terrain quality.

On Heightfield the equal-limit repeats both retained 210.57 MiB of physical density storage and 5,796,000 bytes of reported scratch. Peak density upload was 512 KiB on Repeat and 576 KiB on NoShot, with zero retired vertex bytes and 21 evictions each. The process usage figures above also include graphics, driver overhead and other resources. Per-run widths and payload estimates are available in runs.json and the allocator CSVs. Adding the resource sizes to process usage would double count them.

On the exact 60-byte path, Wide allowed 48 camera grants, 16 refreshes and 64 scratch slots. It performed 2,282 jobs, compared with 1,405 on Repeat. Frame and input medians were 72.69 and 182.67 ms. Adaptive, with the same maxima and a 16 ms target, did 1,411 jobs at 71.90 and 168.24 ms. Its median measured compute span was still 32.32 ms. A budget controller cannot guarantee a deadline when the survivor and cap work alone can exceed the target.

At the original vertex limit, 24 active refresh grants with 48 scratch slots (Focus) gave 117.37 ms median input latency, practically unchanged from 117.67. Median frame time rose from 52.73 to 59.08 ms. At full 512 MiB, the larger visible set with eight refreshes (Physical) yielded 458.02 / 857.28 ms input P50 / P95 and only 10 exact matches out of 110 inputs. FocusPhysical kept camera admission at 24 and ordinary refresh at eight. Raising active refresh to 24 and scratch to 48 reduced these to 224.64 / 312.45 ms and increased exact matches to 28. Maximum continuous P0 wait fell from 14 to four ticks. Mixed focus frames rose from 95 to 102. Many neighboring pages can still show different revisions when the entire affected region exceeds a grant. The group audit applies only to groups that fit. There were 55 complete groups of eight in each equal-limit repeat.

## Deployment guidance and remaining risks

* **UHD 630 editing** — Use Evaluate with 24-byte FP32 position and normal, passive capacity reuse, zero headroom, whole batches, original scratch, original camera and eight refresh grants. Keep the 512 MiB reference limit if the measured process footprint fits. Try the 256 MiB reference limit under pressure and inspect lost detail. Use the 128 MiB reference limit only if the coarser cut is acceptable.
* **UHD 630 viewing** — Full-budget 24-byte flight is a useful quality option under a 128 or 256 MiB mesh constraint. Keep it separate from the editing preset. The larger working set at 512 MiB remains poorly suited to continuous painting.
* **Discrete GPUs, unverified** — Start with exact control and the equal-limit 24-byte reuse variant. Compare the same histories at native frame rates, measure cache and memory traffic and inspect graphics queue overlap before increasing admission. Revalidate native CUDA independently. There is no evidence here for a universal batch size, a gain on a discrete GPU or a numerical bandwidth crossover.

Two failed attempts are excluded from the timing cohort and retained in evidence/failed. DXGI reported device hung (0x887A0006) on Control CaveClay during Undo near frame 213, and on Combined Boundary near frame 35 before the first live stroke. The first log shows a graphics submission stalled for about 3.54 seconds. Both traces end near an incomplete private sampler timestamp. The last visible marker cannot identify the cause. Both routes completed on retry. A separate debug-layer Boundary replay in evidence/debug also completed. **The device hangs remain unresolved.** A repeat under GPU crash capture with queue breadcrumbs is needed before promoting the experiment.

Both CaveFlight runs reproduced 13 frames of same-view coverage loss. All other fully traced routes had zero such frames. No unfunded cover, failed reservation check or partial tracked focus group was found. These checks cover measured histories only. The fence and slot identity rules are documented in the allocator audit. Differences in raster output on divergent histories cannot be attributed to vertex precision alone. The tests do not prove general visual equivalence, sustained stability or starvation freedom.

The review contains 42 completed editor runs, including two profiler-only runs and one timing-only control experiment, 39 interactive timelines, the fixed-work and format sweeps, the offline policy table and diagnostic logs. Slot S02 retains raw traces and the test profiles or lossless deltas for this session. Use [the reproduction guide](wave83.md) to reproduce them.

