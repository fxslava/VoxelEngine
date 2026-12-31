# What the 2.67 µs geology measurement represents

**The 2.67 µs figure describes a small-batch camera replay.** The largest productive frame in that window generated 130 pages. In the same RTX 5070 run, the 20 frames with at least 512 generated pages measured **62.27 ns per page**. They occur in the initial fill, outside the matched camera window.

## Recompute the editor numbers

The [Wave 17 shader workload comparison](w17-integration.md#qualification-on-the-rtx-5070) used P14b on the RTX 5070, preset `integrated`, 960 × 540. The held S10 evidence is `reports/W17-1798723506423930200/A/materials.csv` and `matched.json` at commit `0aabb172a7e8c66f33e307d4833f78852f219317`. Case A has no graph. The separate [field comparison](w17-integration.md#interpreting-the-field-comparison) labels its original coating **field A**, a different workload.

The [matched-window reducer](../tools/w17_review.py#L11-L47) selects frames 1002–1540 inclusive. Of 539 frames, 269 published pages. The median productive batch held six pages. Their mean batch size was 3,410 / 269 = 12.68 pages. The mean bake interval was 9,095.712 / 269 = 33.81 µs. The following breakdown uses the same trace and sums the GPU intervals before dividing by the number of pages.

| Selection | Productive frames | Pages | Bake µs | µs/page |
| --- | ---: | ---: | ---: | ---: |
| Matched, 1–4 pages | 121 | 233 | 4,177.504 | 17.9292 |
| Matched, 5–16 | 94 | 876 | 3,143.296 | 3.5882 |
| Matched, 17–63 | 43 | 1,255 | 1,421.056 | 1.1323 |
| Matched, 64–130 | 11 | 1,046 | 353.856 | 0.3383 |
| Matched, all productive | 269 | 3,410 | 9,095.712 | 2.6674 |
| Full trace, ≥512 | 20 | 54,625 | 3,401.472 | 0.06227 |

A page is a 4³ brick. The matched result is 3,410 × 64 / 9,095.712 = **23.99 million sites/s**, equivalent to **0.375 million pages/s**. The last row uses frames 1–18, 40 and 41. Its 1,513–4,154 page batches delivered **16.06 million pages/s**. These are throughput rates during Bake. The trace does not isolate a fixed dispatch overhead, and the two windows differ in page addresses, demand and residency.

The [GPU stream](../src/material/geoStream.inl) brackets camera generation with stamps 0–1 and BrushFirst generation with 4–5. [MaterialPass::finish](../src/material/materialPass.h) charges edit time only when there are edit jobs. Both windows here had zero edit pages. `shared_detail_us` covers a separate repair pass. The comparison excludes it, scheduling, directory publication and lighting.

## Compare with historical measurements

The [archived RTX 5070 replay](../research/rtx5070/README.md) used fixed job lists, compact slots and a flat neighbor directory. [replay.cpp](../tools/evolution/replay.cpp#L281-L297) times Bake separately from the barrier, state switch and Detail. For each batch size, select `id == P14b` and `round >= 0` in the linked CSV. Take the median of the 20 `bake_us` values and separately the 20 `total_us` values, following the [archived reduction](../research/rtx5070/comparison.py#L11-L49). Multiply µs by 1,000 and divide by the fixed page count to obtain ns/page.

| Pages | Median Bake µs | Bake ns/page | Median total µs | Total ns/page |
| ---: | ---: | ---: | ---: | ---: |
| [128](../research/rtx5070/rtx-128.csv) | 16.448 | 128.50 | 21.248 | 166.00 |
| [512](../research/rtx5070/rtx-512.csv) | 27.264 | 53.25 | 32.960 | 64.38 |
| [2,048](../research/rtx5070/rtx-2048.csv) | 94.032 | 45.91 | 105.664 | 51.59 |
| [8,192](../research/rtx5070/rtx-8192.csv) | 346.672 | 42.32 | 379.056 | 46.27 |

The archived **21.61 million pages/s** is 8,192 / 379.056, including ordering and Detail. The [Wave 15.2 streaming study](w152-results.md) measured geology at **61.05 ns/page** at LOD 5 and **49.76 ns/page** across all levels. Its [large-batch reducer](../tools/w152_throughput.py#L18-L29) requires at least 512 pages and divides the sum of `gpu_us` by total pages. The older [UHD 630 harness](../tools/w12/README.md) runs a different adapter and 512 synthetic pages, with material encoding, editor field lookup and gradients outside its measurement.

Use matched camera windows to assess the cost of servicing small updates. Use matched large batches, the same generator and an explicit timer scope for throughput comparisons. A direct slowdown ratio between the 8,192-page standalone result and the 2.67 µs camera result would conflate those experiments.
