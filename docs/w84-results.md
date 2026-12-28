# Wave 8.4 matched measurements

Intel UHD 630, native DX12, 1280×720. Each arrow runs from the control to the combined candidate. Times are milliseconds. Each workload is a separate editor process. The CPU, compute and direct lanes overlap. FPS uses the mean graphics completion interval. CPU and direct columns show medians. P95 and maximum refer to completion intervals. Routes exclude 32 warmup frames and unretired tails.

## Integrated

| Route | Control | CPU | Direct | P50 | P95 | Maximum | FPS |
|---|---|---|---|---|---|---|---|
| Still | RepeatBase | 49.92 → 33.53 | 49.66 → 33.21 | 49.93 → 33.52 | 52.78 → 44.04 | 58.59 → 50.55 | 19.92 → 28.37 |
| Flight | Isolated | 31.86 → 33.60 | 31.64 → 24.13 | 32.04 → 33.58 | 39.84 → 43.03 | 41.74 → 50.08 | 30.07 → 28.50 |
| Turn | Isolated | 49.93 → 35.69 | 49.68 → 35.38 | 49.98 → 35.47 | 58.70 → 48.91 | 60.92 → 50.82 | 19.94 → 26.95 |
| Return | Isolated | 32.29 → 26.60 | 31.98 → 24.70 | 32.30 → 26.62 | 40.58 → 40.05 | 44.95 → 47.58 | 29.95 → 37.78 |
| Entrance | Isolated | 67.53 → 48.12 | 67.24 → 47.85 | 67.55 → 48.13 | 68.38 → 54.95 | 73.09 → 60.81 | 14.87 → 20.51 |
| CaveFlight | Isolated | 62.38 → 42.13 | 62.07 → 41.83 | 62.38 → 42.10 | 65.38 → 51.03 | 67.61 → 56.38 | 17.62 → 23.70 |
| Height | Fixed | 49.63 → 42.11 | 45.67 → 32.13 | 50.33 → 43.03 | 60.78 → 51.18 | 71.11 → 69.70 | 20.20 → 23.52 |
| Build | Isolated | 51.32 → 43.37 | 39.72 → 31.37 | 51.08 → 43.59 | 56.76 → 48.41 | 190.41 → 213.98 | 19.01 → 23.36 |

## Cinematic

| Route | Control | CPU | Direct | P50 | P95 | Maximum | FPS |
|---|---|---|---|---|---|---|---|
| Still | CineIsolated | 132.88 → 98.25 | 132.68 → 98.02 | 132.95 → 98.27 | 135.10 → 119.81 | 139.43 → 125.69 | 7.52 → 9.85 |
| Flight | CineIsolated | 107.24 → 94.86 | 107.00 → 94.50 | 107.27 → 94.90 | 122.93 → 113.33 | 129.32 → 118.09 | 9.13 → 10.85 |
| Turn | CineIsolated | 133.43 → 115.39 | 133.18 → 114.17 | 133.43 → 114.12 | 140.51 → 126.78 | 143.62 → 129.44 | 7.51 → 9.11 |
| Return | CineIsolated | 107.32 → 95.66 | 107.01 → 95.28 | 107.26 → 95.59 | 123.02 → 112.38 | 129.83 → 117.96 | 9.18 → 10.81 |
| Entrance | CineIsolated | 144.19 → 113.40 | 143.94 → 113.09 | 144.23 → 113.33 | 147.53 → 131.23 | 153.54 → 136.95 | 6.93 → 8.67 |
| CaveFlight | CineIsolated | 131.88 → 101.01 | 131.57 → 100.61 | 131.84 → 100.86 | 136.07 → 120.85 | 137.54 → 122.41 | 8.17 → 9.69 |
| Height | CineFixed | 119.60 → 106.78 | 119.13 → 105.24 | 119.47 → 105.77 | 137.89 → 121.65 | 142.27 → 126.27 | 8.03 → 9.25 |
| Build | CineIsolated | 136.09 → 124.78 | 129.59 → 115.06 | 137.41 → 125.79 | 145.91 → 135.33 | 305.74 → 273.91 | 7.32 → 8.29 |

## Repeatability

| Route | Control | Candidate | Active P50 | Route P50 | FPS |
|---|---|---|---|---|---|
| Height | RepeatBase | Repeat | 50.04 → 41.25 | 48.49 → 39.53 | 20.84 → 25.83 |
| Still | RepeatBase | Repeat | 50.08 → 32.80 | 49.93 → 32.81 | 19.92 → 29.12 |
| Flight | FlyBase | FlyRepeat | 44.97 → 37.35 | 44.70 → 34.30 | 23.27 → 27.82 |
| Height | Present | Tearing | 47.03 → 35.34 | 47.36 → 35.34 | 21.93 → 26.58 |
| Still | Present | Tearing | 48.69 → 34.57 | 48.61 → 34.82 | 22.87 → 27.26 |

The main matrix recorded 0 of 370 samples with two or more processes each using at least 10% of a 3D engine. The two-second samples are a contention indicator. They cannot rule out brief interruptions. Repeat reverses the order of the candidate and the control. Present and Tearing are separate pacing diagnostics on a later build, both with candidate shaders.

NoTraceBase Heightfield profiler tail with timeline and page tracing disabled had CPU P50 47.79 and direct P50 41.37.

NoTrace Heightfield profiler tail with timeline and page tracing disabled had CPU P50 38.35 and direct P50 28.26.

## Independent switches

Each run changes only the named option. Timings are mean exclusive GPU duration across all measured frames. Reuse can remove an entire pass. Completion intervals include every queue and observed scheduling delay.

| Option | View | Pass | Mean GPU | Median frame | P95 frame |
|---|---|---|---|---|---|
| FixedCamera | Height | GBuffer terrain | 9.23 → 9.66 | 50.33 → 51.80 | 60.78 → 68.32 |
| FixedSun | Height | Shadow 0 | 3.66 → 3.26 | 50.33 → 51.36 | 60.78 → 66.83 |
| FixedSun | Height | Shadow 1 | 3.40 → 3.61 | 50.33 → 51.36 | 60.78 → 66.83 |
| FixedGI | Height | GI Capture | 4.86 → 2.97 | 50.33 → 50.67 | 60.78 → 63.74 |
| FixedLookup | Height | Deferred composition | 18.66 → 15.48 | 50.33 → 50.42 | 60.78 → 63.04 |
| FixedOrder | Height | GBuffer terrain | 9.23 → 5.35 | 50.33 → 50.21 | 60.78 → 57.01 |
| FixedReuse | Still | Shadow 0 | 2.88 → 0.58 | 49.93 → 50.33 | 52.78 → 62.62 |
| FixedReuse | Still | GI Capture | 4.70 → 0.92 | 49.93 → 50.33 | 52.78 → 62.62 |
| FixedTags | Entrance | Material feedback | 8.32 → 2.42 | 67.55 → 66.82 | 68.38 → 68.50 |
| FixedFilter | Entrance | Deferred composition | 40.41 → 39.26 | 67.55 → 81.11 | 68.38 → 83.97 |

## GPU work

Mean exclusive duration per measured frame, including zero on skipped passes. The critical column is the mean contribution of measured work to one maximizing path. It excludes residual scheduling gaps. A dash indicates no recorded operation.

### Integrated · Entrance

| Operation | Mean | Critical |
|---|---|---|
| Cull camera | — → 0.02 | — → 0.02 |
| GBuffer terrain | 6.00 → 3.79 | 6.00 → 3.79 |
| Cull shadow | — → 0.01 | — → 0.01 |
| Shadow 0 | 2.24 → 0.27 | 2.24 → 0.27 |
| Shadow 1 | 2.17 → 0.29 | 2.17 → 0.29 |
| Cull GI | — → 0.00 | — → 0.00 |
| GI Clear | 0.28 → 0.04 | 0.28 → 0.04 |
| GI Capture | 3.40 → 0.22 | 3.40 → 0.22 |
| Probe Trace | 0.34 → 0.31 | 0.34 → 0.31 |
| Probe Publish | 0.04 → 0.08 | 0.04 → 0.08 |
| Material feedback | 8.32 → 2.11 | 8.32 → 2.11 |
| Deferred composition | 40.41 → 36.44 | 40.41 → 36.44 |
| TAA_Pass | 1.54 → 1.59 | 1.54 → 1.59 |
| Tonemap_Pass | 0.42 → 0.43 | 0.42 → 0.43 |
| ImGui | 0.69 → 0.84 | 0.69 → 0.84 |

Mean critical residual 0.83 → 0.74. Median graphics ring wait 60.17 → 42.48. Median compute overlap with prior graphics 0.70 → 0.66.

### Integrated · Height

| Operation | Mean | Critical |
|---|---|---|
| Cull camera | — → 0.02 | — → 0.02 |
| GBuffer terrain | 9.23 → 4.84 | 7.17 → 4.08 |
| Cull shadow | — → 0.03 | — → 0.03 |
| Shadow 0 | 3.66 → 1.74 | 2.84 → 1.41 |
| Shadow 1 | 3.40 → 2.48 | 2.67 → 2.01 |
| Cull GI | — → 0.01 | — → 0.01 |
| GI Clear | 0.33 → 0.21 | 0.27 → 0.17 |
| GI Capture | 4.86 → 1.88 | 3.77 → 1.55 |
| Probe Trace | 0.36 → 0.33 | 0.28 → 0.27 |
| Probe Publish | 0.05 → 0.08 | 0.04 → 0.07 |
| Deferred composition | 18.66 → 15.51 | 14.52 → 13.29 |
| TAA_Pass | 1.49 → 1.43 | 1.17 → 1.24 |
| Tonemap_Pass | 0.44 → 0.44 | 0.33 → 0.37 |
| ImGui | 1.10 → 1.00 | 0.82 → 0.84 |

Mean critical residual 8.56 → 12.35. Median graphics ring wait 28.77 → 31.25. Median compute overlap with prior graphics 4.56 → 0.00.

### Cinematic · Entrance

| Operation | Mean | Critical |
|---|---|---|
| Cull camera | — → 0.02 | — → 0.02 |
| GBuffer terrain | 6.01 → 3.76 | 6.01 → 3.76 |
| Cull shadow | — → 0.01 | — → 0.01 |
| Shadow 0 | 3.55 → 0.27 | 3.55 → 0.27 |
| Shadow 1 | 3.69 → 0.37 | 3.69 → 0.37 |
| Shadow 2 | 2.62 → 0.30 | 2.62 → 0.30 |
| Shadow 3 | 2.29 → 0.36 | 2.29 → 0.36 |
| Cull GI | — → 0.00 | — → 0.00 |
| GI Clear | 2.24 → 0.38 | 2.24 → 0.38 |
| GI Capture | 4.69 → 0.53 | 4.69 → 0.53 |
| Probe Trace | 4.05 → 4.35 | 4.05 → 4.35 |
| Probe Publish | 0.05 → 0.08 | 0.05 → 0.08 |
| Material feedback | 7.77 → 2.16 | 7.77 → 2.16 |
| CineHorizon | 2.94 → 3.02 | 2.94 → 3.02 |
| CineAO | 4.24 → 4.61 | 4.24 → 4.61 |
| Deferred composition | 92.90 → 87.73 | 92.90 → 87.73 |
| TAA_Pass | 1.69 → 1.70 | 1.69 → 1.70 |
| CineBloom | 0.74 → 0.75 | 0.74 → 0.75 |
| Tonemap_Pass | 0.72 → 0.73 | 0.72 → 0.73 |
| ImGui | 0.73 → 0.79 | 0.73 → 0.79 |

Mean critical residual 1.63 → 1.53. Median graphics ring wait 135.84 → 107.55. Median compute overlap with prior graphics 0.77 → 0.65.

### Cinematic · Height

| Operation | Mean | Critical |
|---|---|---|
| Cull camera | — → 0.02 | — → 0.02 |
| GBuffer terrain | 8.07 → 4.30 | 8.02 → 3.71 |
| Cull shadow | — → 0.07 | — → 0.06 |
| Shadow 0 | 5.43 → 2.62 | 5.40 → 2.22 |
| Shadow 1 | 5.75 → 3.42 | 5.71 → 2.90 |
| Shadow 2 | 5.03 → 3.60 | 5.01 → 3.08 |
| Shadow 3 | 3.20 → 2.71 | 3.18 → 2.31 |
| Cull GI | — → 0.02 | — → 0.01 |
| GI Clear | 2.23 → 2.02 | 2.22 → 1.73 |
| GI Capture | 5.48 → 2.85 | 5.45 → 2.40 |
| Probe Trace | 4.98 → 4.85 | 4.95 → 4.26 |
| Probe Publish | 0.05 → 0.08 | 0.05 → 0.07 |
| CineHorizon | 3.08 → 3.03 | 3.06 → 2.62 |
| CineAO | 5.12 → 4.57 | 5.09 → 3.98 |
| Deferred composition | 67.37 → 63.29 | 66.94 → 55.37 |
| TAA_Pass | 1.47 → 1.46 | 1.46 → 1.28 |
| CineBloom | 0.74 → 0.74 | 0.74 → 0.64 |
| Tonemap_Pass | 0.73 → 0.73 | 0.72 → 0.63 |
| ImGui | 0.81 → 0.82 | 0.81 → 0.70 |

Mean critical residual 1.21 → 13.40. Median graphics ring wait 76.92 → 70.02. Median compute overlap with prior graphics 4.40 → 4.35.

## Input response

Diagnostic runs use full event and raster instrumentation without screenshots. The center measurement is the first displacement above the measured pre-input noise floor sustained across two frames, compared to the same camera and temporal phase without edits. Pixel times for individual inputs use inferred ownership or a later coalesced revision. Tone mapping and CPU Present return do not measure display scanout.

| Route | Run | Previews | Exact / coalesced | First surface frames | First terrain end | First tonemap end | Pixel proxy P50 / P95 |
|---|---|---|---|---|---|---|---|
| Height | Response | 110 | 55 / 55 | 1 | 130.82 | 159.02 | 78.00 / 115.93 |
| Height | Latency | 110 | 55 / 55 | 1 | 159.20 | 181.26 | 55.80 / 98.24 |
| Build | Response | 110 | 55 / 55 | 1 | 265.77 | 301.12 | 67.52 / 120.20 |
| Build | Latency | 110 | 55 / 55 | 1 | 240.54 | 268.97 | 58.89 / 105.07 |

## Geometry

Medians for executed passes in the separate matched capture runs. A reused shadow or surface has no raster row. The count column gives raster frames. IA mismatches compare measured hardware totals to reconstructed nonempty commands. The clipper can split inputs. Samples include overdraw.

| Scene view | Side | Pass | Count | Resident | Selected | Submitted | Triangles | Clip output | Samples/pixel | Pitch m | IA mismatches |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Entrance | FinalImages | GBuffer terrain | 94 | 374 | 299 | 101 | 389725 | 155327 | 1.10 | — | 0 |
| Entrance | FinalImages | Shadow 0 | 13 | 374 | 268 | 201 | 608896 | 560026 | 0.91 | 1.99 | 0 |
| Entrance | FinalImages | Shadow 1 | 13 | 374 | 268 | 245 | 695874 | 695874 | 0.15 | 7.97 | 0 |
| Entrance | FinalImages | GI Capture | 13 | 374 | 268 | 86 | 330158 | 309580 | 3.00 | — | 0 |
| Still | FinalImages | GBuffer terrain | 94 | 436 | 363 | 128 | 498330 | 202528 | 1.07 | — | 0 |
| Still | FinalImages | Shadow 0 | 19 | 432 | 343 | 146 | 634440 | 556579 | 1.51 | 1.99 | 0 |
| Still | FinalImages | Shadow 1 | 19 | 432 | 343 | 259 | 974889 | 936002 | 1.01 | 7.97 | 0 |
| Still | FinalImages | GI Capture | 19 | 432 | 343 | 80 | 368376 | 312502 | 5.98 | — | 0 |
| Entrance | RefImages | GBuffer terrain | 94 | 374 | 299 | 101 | 389725 | 155327 | 2.50 | — | 0 |
| Entrance | RefImages | Shadow 0 | 94 | 374 | 299 | 275 | 809986 | 674138 | 0.92 | 1.99 | 0 |
| Entrance | RefImages | Shadow 1 | 94 | 374 | 299 | 275 | 809986 | 809986 | 0.15 | 7.97 | 0 |
| Entrance | RefImages | GI Capture | 94 | 374 | 299 | 275 | 809986 | 444405 | 4.83 | — | 0 |
| Still | RefImages | GBuffer terrain | 94 | 436 | 363 | 128 | 498330 | 202528 | 3.55 | — | 0 |
| Still | RefImages | Shadow 0 | 94 | 436 | 363 | 286 | 1066237 | 624551 | 1.53 | 1.99 | 0 |
| Still | RefImages | Shadow 1 | 94 | 436 | 363 | 286 | 1066237 | 1012808 | 1.01 | 7.97 | 0 |
| Still | RefImages | GI Capture | 94 | 436 | 363 | 286 | 1066237 | 363196 | 10.72 | — | 0 |

## Visual and temporal comparisons

Peak MAE is the largest frame mean absolute difference per 8-bit RGB channel. Temporal error compares signed changes between successive sampled images. D32, coverage and shadow columns count frames with any difference. Page-set differences compare nonempty keys, revisions, body and draw counts. They are evidence of asynchronous publication and do not compare vertex contents.

| Side | View | Frames | Peak MAE | Peak temporal | D32 | Coverage | Shadow | Page set |
|---|---|---|---|---|---|---|---|---|
| FinalImages | Build | 5 | 0.0042 | 0.0042 | 0 | 0 | 0 | 0 |
| FinalImages | CaveFlight | 4 | 0.0039 | 0.0039 | 0 | 0 | 0 | 0 |
| FinalImages | Convergence | 19 | 5.5678 | 6.1659 | 0 | 0 | 0 | 0 |
| FinalImages | Empty | 4 | 3.9418 | 6.0674 | 1 | 0 | 1 | 1 |
| FinalImages | Entrance | 7 | 0.0297 | 0.0301 | 0 | 0 | 0 | 0 |
| FinalImages | Flight | 4 | 0.2257 | 0.2296 | 0 | 0 | 0 | 0 |
| FinalImages | Height | 5 | 0.2559 | 0.2565 | 0 | 0 | 0 | 0 |
| FinalImages | Return | 6 | 0.6465 | 0.6504 | 1 | 0 | 1 | 1 |
| FinalImages | Room | 22 | 0.7601 | 0.7648 | 1 | 0 | 1 | 1 |
| FinalImages | Settling | 13 | 8.0544 | 8.593 | 0 | 0 | 0 | 1 |
| FinalImages | Still | 7 | 0.2418 | 0.2085 | 0 | 0 | 0 | 0 |
| FinalImages | Sun | 3 | 0.4216 | 0.4012 | 0 | 0 | 0 | 0 |
| FinalImages | Turn | 7 | 0.4004 | 0.592 | 0 | 0 | 0 | 0 |
| CineReview | Entrance | 7 | 0.0179 | 0.0179 | 0 | 0 | 0 | 0 |
| CineReview | Still | 7 | 0.3251 | 0.3324 | 0 | 0 | 0 | 0 |
