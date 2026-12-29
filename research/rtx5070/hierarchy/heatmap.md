# Pixel coverage, distance and mip-chain measurements

Set `ISOLITH_GEO_SCHEDULER` to 0 for production, 1 for proximity or 2 for hybrid. The scheduler choice works independently of measurement. For diagnostic launches, set `ISOLITH_MATERIAL_TRACE` to a new private materials.csv and `ISOLITH_GEO_DISTANCE=1`. Optionally set `ISOLITH_GEO_HEATMAP` to one-based material frames separated by commas. Keep the viewport fixed during the capture.

The [Inspect shader](../../../src/shaders/w6Feedback.hlsl) evaluates the same visible surface and complete trilinear footprints as [lighting](../../../src/shaders/w6Lighting.hlsli). It uses Euclidean camera-to-surface distance in metres. Band IDs 0–5 cover [0,2), [2,5), [5,15), [15,50), [50,200) and [200,∞). One row per band per frame is written to materials.csv.bands.csv. Blank views and empty bands yield count zero and have no defined mean or fraction.

| Recorded quantity | Interpretation |
|---|---|
| visible | All eligible terrain pixels in the band, including holes |
| exact | Complete requested footprint, including the adjacent coarser level when the request is fractional |
| fine_only | Fine footprint present but required blend neighbor missing. Lighting keeps the fine level alone |
| coarse | Fine footprint missing, first complete coarser footprint used |
| uncovered | No complete footprint at the requested or any coarser level |
| requested_q8 | Sum of requested levels over visible terrain |
| covered_requested_q8, resolved_q8 | Sums over covered pixels only. Exact pixels retain the fractional request |
| deficit_q8, max_deficit_q8 | Sum and maximum of positive resolved minus requested level. Fine-only and holes contribute zero |
| coarse_le1, coarse_le2 | Cumulative counts of coarse fallbacks with quantized loss at most one or two levels |

Levels are rounded to the nearest 1/256 level before reduction. Divide sums by 256 and the corresponding count. Divide the peak by 256 only. For a signed display as in views 24/25 subtract the configured refinement from both level means. Differences do not require that adjustment. Report the uncovered fraction separately. Fallback equals fine_only plus coarse. A fine-only sample is inexact even though its positive deficit is zero.

The last three CSV fields apply to the entire frame and repeat in each of the six rows. Take them once per frame. The [scheduler diagnostic](../../../src/material/pyramid.inl) follows the unique direct requests in the accepted, delayed CPU feedback through the full parent support closure after publication. ready_chains counts all complete chains and complete_chains counts complete chains containing a newly published dependency or endpoint. chain_us records the CPU cost, including memoization by physical slot. These page counts are distinct from post-publication visibility in the current camera.

This option extends one [existing ring transfer](../../../src/material/materialPass.h) by 9,216 bytes per diagnostic frame and four bytes per rendered pixel on selected frames. The shader aggregates wave totals into 32 tile stripes to bound Q8 sums. It adds no new readback, fence, frame barrier or per-level CPU synchronization. Counter aggregation, optional pixel copies and the CPU chain diagnostic still cost time. Leave these diagnostics off in baseline timing runs.

## Reconstruct and verify

Run `python -B research/rtx5070/hierarchy/heatmap.py RUN --out OUT` after the editor exits. [The reducer](heatmap.py) checks six-band totals against the independent coverage counters, including blank frames. For each requested capture, it reconstructs all twelve band metrics from actual visible pixels and requires exact agreement before writing an unfiltered image. The binary header contains width, height and frame as little-endian uint32 values. Each row-major uint32 pixel stores state in bits 0–2, band in 3–5, requested Q8 level in 6–17 and resolved Q8 level in 18–29. Sky is zero.

| State | Color |
|---|---|
| Background | Gray #171d27 |
| Exact | Green #1b9a73 |
| Fine only | Cyan #3cc8ea |
| Coarser by at most one level | Yellow #fad556 |
| Coarser by more than one and at most two levels | Orange #f38b2b |
| Coarser by more than two levels | Red #de3d3a |
| Uncovered | Magenta #d24ec9 |
