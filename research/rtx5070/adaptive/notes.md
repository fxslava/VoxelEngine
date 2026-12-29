# Adaptive residency costs on the RTX 5070

**The largest measured material stage during travel was GPU planning.** At a 600 µs MotionAdaptive target, planning alone took 344 µs per frame for P7a and 395 µs for P14b. Feedback and compaction together took about 21 µs for either generator. The budget limits the work proposed for baking and detail repair. Planning, index publication and the rest of the graphics queue can still exceed that target.

## The measured work

These are means over the 72 travel frames (161–232) of the validated Mountain out-and-back camera. The two fast legs occupy 185–196 and 197–208. Each replay uses 1280 × 720, a 512 MiB pool, 8× tiling, 1 texel/pixel and one feedback sample per 8 × 8 tile. Controller motion uses a fixed 16,667 µs step. All durations in this table are milliseconds per frame, from GPU profiler scopes.

| MotionAdaptive at 600 µs | P7a | P14b |
|---|---:|---:|
| Feedback | 0.009 | 0.009 |
| Compaction | 0.012 | 0.012 |
| GPU planning | 0.344 | 0.395 |
| Bake | 0.100 | 0.057 |
| Index publication | 0.137 | 0.155 |
| Gradients and AO | 0.095 | 0.083 |
| **Six material scopes** | **0.696** | **0.711** |
| Diagnostic pixel coverage | 0.265 | 0.472 |
| Other graphics work and gaps | 1.331 | 1.230 |
| **Full GPU frame** | **2.292** | **2.413** |

The six sibling scopes sum before rounding. Other graphics work is the residual of the full queue span after subtracting these scopes and pixel coverage. It includes anything outside them, including synchronization gaps. This accounting cannot identify the particular dependency holding up a frame. CPU work overlaps GPU execution.

## Slow frames and the cost of measuring

The four slowest GPU travel frames for P7a averaged 4.035 ms. Only 0.534 ms fell inside the six material scopes, 0.221 ms in coverage and 3.279 ms elsewhere. For P14b the corresponding 4.190 ms comprised 0.748 ms, 1.750 ms and 1.692 ms. These are averages on **the same four frame IDs** per generator. Summing the P95 of each stage would mix different frames.

The four slowest CPU travel frames averaged 6.281 ms and 6.303 ms respectively. The graphics frame fence call occupied 4.869 ms and 4.635 ms of these CPU spans. That call waits for reuse of a ring slot and can reflect earlier GPU work. Its duration cannot be assigned to generation in the current frame.

In the separate [runs without pixel diagnostics](clean.csv), P7a/P14b travel GPU P50 was 1.605/1.671 ms and P95 was 3.905/3.929 ms at 600 µs. At 2,000 µs, P50 was 1.805/1.630 ms and P95 was 3.819/3.813 ms. Use these for frame-cost estimates. The diagnostic scope alone cannot account for all differences between separate launches.

## Trading generation time for coverage

The controller timestamps the Bake and detail work directly. These intervals are narrower than the corresponding [profiler scopes](../../../src/material/geoStream.inl). Their sum determines each overrun. It is already included in the graphics timings above. At 600 µs, MotionAdaptive averaged 160/117 µs of directly measured generation over travel, including frames with little new work. The P95 values were 631/385 µs. An affordable average can coexist with expensive individual frames.

| Policy and target | P7a exact | P14b exact | P7a overruns / 72 | P14b overruns / 72 |
|---|---:|---:|---:|---:|
| Legacy 600 µs | 22.32% | 25.96% | 15 | 17 |
| ProximityFirst 600 µs | 19.36% | 25.17% | 15 | 13 |
| CoverageFirst 600 µs | 23.57% | 27.10% | 12 | 9 |
| MotionAdaptive 300 µs | 7.27% | 13.75% | 2 | 4 |
| MotionAdaptive 600 µs | 13.46% | 20.45% | 4 | 3 |
| MotionAdaptive 1,000 µs | 17.86% | 21.43% | 1 | 4 |
| MotionAdaptive 2,000 µs | 21.59% | 22.04% | 0 | 0 |

Exactness here always requires the original full-resolution filter footprint. [Target attainment](windows.csv) separately measures whether the resolved LOD is at least as fine as the relaxed target. Even with lower strict exactness, MotionAdaptive at 600 µs left only 0.0396% of travel terrain observations uncovered for either generator. Other inexact pixels had fallback. At 2,000 µs the uncovered share increased to 0.0694% on both runs. These are single trials and do not establish a monotonic response to budget.

The [4,352-frame stationary checks](long.csv) at 600 µs reached sustained global 99% at frames 246/214 and 100% at 1,201/1,137 for P7a/P14b. The last publications were at 1,216/1,152. Both ended with 64 fully exact frames and zero evictions in that interval. Stationary checks started cold and did not follow the travel route.

## Excluded sculpt failure

One P14b MotionAdaptive 2,000 µs visual run failed three frames after the frame 146 subtract edit. [Frame 149](failed-sculpt.csv) recorded **feedback_overflow = 55, zero admissions and 3,338 uncovered pixels out of 921,030**. Frame 150 admitted 6,970 pages and returned to zero holes. The [logged counter](../../../src/material/materialPass.h) combines invalid feedback and failure flags. It cannot identify 55 distinct missing keys or isolate a unique cause. The [planner](../../../src/shaders/geoPlan.hlsl) suppresses admissions on an invalid plan.

The excluded trace remains available for diagnosis. The visual comparison uses a repeat of that entire case. On its frame 149 the combined counter was zero, 2,094 pages were admitted and no pixels were uncovered. The two runs had different visible pixel totals. A clean repeat leaves the original failure unresolved. Timed travel uses separate launches.

## Reproduction and interpretation

Run `python -B critical.py` from this directory. The script reads [per-frame evidence](frames.csv.gz) and regenerates [critical.csv](critical.csv). The mean, P50, P95 and P99 apply to each field individually. The gpu_tail and cpu_tail rows average the slowest 5% of frame spans on the indicated lane, rounded up. The tail_frames column lists their one-based IDs. Exact and uncovered fractions use pooled visible pixels, and overruns are counts. Short windows may have only one tail frame. Travel contains the near, flight, return_flight and approach windows. Cold includes launch, while cold_after_start drops only frame 1. Turn and edit come from visual captures and include capture overhead.
