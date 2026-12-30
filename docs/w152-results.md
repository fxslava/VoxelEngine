# Native DX12 qualification · Wave 15.2

## Checkpoints and evidence

The S06 control is 35070b67f103c551a0a4a2863dde0c0d561463de. Its S03 ancestor is ad8e8f2dfc7dcda305e8f8212e390c6d3919512e. The control binary in the S07 control worktree uses the corrected revision. Both evaluation checkouts remain separate. Reproduction and launch instructions are in [the review guide](w152.md). The local S07 reports directory contains the original captures, traces and interactive HTML reports. Keep each case directory beside the HTML. Each run records its exact revision, process arguments, overrides, executable hash and input map digest in run.json.

### First qualification

The 47-case campaign at dad10b1f includes the calibrated overlay, a separate run with no material overlay and the original controls. Additional saved scenes, interactive drags, density probes and the 160 m extended reference have independent receipts. The coverage switch is optional throughout. Here are uncapped CPU frame medians in milliseconds, followed by median GPU graphics span. Percentiles, nested scopes, working sets, invalidation and throughput are in tables.md, statistics.json and performance.html in the reports directory. No screenshot export contributes to these timing windows.

| Lighting | Output | S06 | 15.2 overlay off | 15.2 projected control |
|---|---|---:|---:|---:|
| Full | 1920 × 1080 | 6.715 / 6.561 | 7.169 / 6.951 | 10.117 / 9.806 |
| Full | 2560 × 1440 | 10.405 / 10.166 | 10.824 / 10.567 | 15.577 / 15.332 |
| Simplified | 1920 × 1080 | 2.974 / 2.775 | 2.903 / 2.780 | 4.192 / 4.020 |
| Simplified | 2560 × 1440 | 4.146 / 3.931 | 4.053 / 3.867 | 6.516 / 6.262 |

The 1080p Full control with terrain vegetation disabled was initially 9.230 ms CPU. A separate lighting pipeline without the large projection loops brought median deferred composition from 4.955 to 3.066 ms and median frame rate from about 108 to 139 FPS. S06 reached about 149 FPS. The 15.2 CPU P99 of 14.296 ms in that short window warrants longer sampling. In the old projection mode at 1080p the composition median was 5.828 ms. At 1440p it was 9.979 ms. There is a real lighting cost even without recording. Full foliage now participates in deferred HDR shading. The old foliage pass ran after display processing.

The much slower original flight export synchronously read back and compressed two PNGs per capture. Median CPU time on export frames was about 523 ms versus 2.35 ms between them. The GPU median was 8.59 ms. The lossless review stream skips the UI copy and expensive compression search except for UI exercises. Export frames fell to about 38 ms and the 241-pose run fell from 144 to 30 seconds including startup. The encoded review plays at 24 fps. Neither that rate nor the export loop is the interactive frame rate.

A daylight direct-only / one-sky-bounce pair measured 0.187 / 0.189 ms for the complete probe trace and 3.087 / 3.074 ms for composition. The difference is too small to assign a stable incremental cost. The reflection reuses the existing trace. The [environment guide](w152-environment.md) describes its one-bounce, vertical clearance and shadow limitations. The lit comparison and the indirect probe view show the effect separately.

### Authoring, occlusion and recovery

The matched comparison used the same saved distributions and camera script. All 76 samples per resolution and lighting pair matched S06 in anchor count, XOR and sum, with the projected overlay both enabled and disabled. No density, distance or budget reductions were used. Full 1080p DXGI local high samples were 1,828, 1,902 and 1,955 MiB in the three columns respectively. These high samples include other allocations. They do not isolate resource lifetime.

The multi-layer replay drove three different targets through the viewport. Erase-all, undo and redo advanced each target revision. The saved stack reopened unchanged. Density input hit at most four admission chunks per frame and recorded three cube evictions across the layer exercise. The isolated color interval recorded zero admissions and zero density composition. The 56 active input samples measured 3.111 / 3.986 / 5.118 ms for P50 / P95 / P99, or 4.083 / 5.424 / 7.160 ms with terrain coverage. The nine primitive drags provided 135 active samples at 7.046 / 8.144 / 8.719 ms. These measure input to render return. Presentation and monitor delay are outside that interval. Scene entities, geometry, voxel snapshot and world matched on reopen. Spline exercise passed independently.

I inspected the original handle and spline drag captures, density brush, inspector, lighting, chamber, wall and roof shots. In the two-chamber scene the side wall has sideways placements, the cave floor has visible vegetation and the roof blocks the plants above it. With upper vegetation alternately disabled and enabled, the under-ceiling mean absolute difference was 0.00143 and the maximum was 0.02254 after reversing the display gamma. This is an image difference test with temporal lighting active. The roof view confirms plants grew above the ceiling. The calcite demonstration is derived from a rock. Foliage receives lighting and terrain shadows but does not cast additional shadows or occlude probe rays.

### Calibrated control

For the full-density meadow the six-density comparison measured 74.6%, 75.0%, 74.9% and 75.9% coverage overhead. Looking across it, coverage was 99.16%, 98.61%, 99.08% and 99.04%. The last two measurements had zero visible vegetation geometry. The largest full-density oblique mean albedo deviation from the near reference was 0.01956 in linear RGB norm, against a 0.05171 maximum for lit color. The calibration does not exactly conserve apparent area at every density. The reference region is 60 square metres, and the distant oblique view has far fewer visible pixels per cell.

The separate forced-level probe on a different patch measured 87.51–88.36% coverage for P14b and P7a with geometry disabled. The largest step between neighbors was 0.712 percentage points. Earliest observed parent fallback retained at least 87.51%. At the finest requested level only 24.91% and 25.76% of the full viewport were exact respectively. The resolver used valid parents elsewhere. At the far Vista pose 87.34% of resolved terrain contributed equivalent vegetation area. This includes terrain with different eligibility from the survey rectangle. While the rendered views stayed green, smooth distant slopes still retained a rock-like appearance. This motivated [the additional surface study](w152-meadow.md).


## Statistical representation

The automatic branch was qualified at 54aa3058. Both offline libraries were rebuilt against the original v1 files. Nine individual assets and nine cluster assets passed the byte, alpha, normal, depth and statistic checks. The six seeded 16 m square recipes at two resolutions include 497, 1,429 and 5,706 instances each for the sparse, meadow and dense presets. The 1024² production input has mean raw alpha 0.081689. This measures a single flat patch of modeled plants. The terrain integrates the procedural blade population and actual rules separately.

| Matched automatic route | CPU median ms | GPU median ms | FPS from CPU median | Deferred ms | DXGI MiB |
|---|---:|---:|---:|---:|---:|
| Full 1080p | 8.702 | 8.495 | 114.9 | 4.773 | 1,961 |
| Full 1440p | 13.256 | 13.041 | 75.4 | 8.097 | 2,138 |
| Simplified 1080p | 3.732 | 3.570 | 267.9 | 1.625 | 1,704 |
| Simplified 1440p | 5.466 | 5.304 | 183.0 | 2.784 | 1,817 |

The 76/76 anchor matches held for all four new runs. The manual production review uses a calibrated meadow. The performance route preserves the original stack, including terrain inheritance, and changes the surface model and normal strength in the private recipe. On the separate long round trip the CPU median fell from 9.812 to 8.574 ms and the GPU median from 9.589 to 8.364 ms. The 160 m geometry and card reference took 7.980 / 7.819 ms and peaked at 2,386 MiB. It runs out of vegetation past its draw range.

### Where does detailed projection matter?

In the fixed-camera study B and C bake tile fluctuations. G removes those fluctuations while retaining the identical optical integral. Over the common exact pixels B changed mean absolute unlit linear color by 0.00164 at LOD 1, 0.00102 at LOD 5, 0.00050 at LOD 7 and 0.00018 at LOD 8. At LOD 4, 5.12% of pixels exceeded 1/255 mean absolute RGB error. At LOD 5, 2.63% exceeded it. At LOD 8, none exceeded it. The coarsest two levels matched the statistical baseline to PNG precision. The first sustained low-signal level under the stricter joint test was 8. The test requires at least 95% common exact support, MAE below 0.0005 and P95 below 1/255 in both tile modes for every remaining level. Quantization can conceal residual differences.

The artist default of **5** switches when 95% of samples fall below 1/255, equivalent to about 3.05 cm per material texel at the Mountain grid spacing. Set it to **8** to hold the tile through 7. The reduced band starts at 9. All are expressed at refinement five. This is a visual recommendation. The statistical shader did not consistently win the independent two-adjacent-level deferred composition test at any LOD. For example, at LOD 1 full grain cost 3.067 ms for composition, against 3.039 ms for the detailed page. Their respective active generation costs were 35.0 and 39.4 ns per page. At LOD 11 the fixed camera generated one page. The much higher apparent per-page cost there includes almost the entire dispatch overhead. Use the separate throughput test to compare large batches.

The short fixed-camera study had about 2.5% exact support per method at LOD 0. Its images show parent fallback. The crossover calculation uses the exact intersection and rejects a performance decision there. The longer mip campaign gives the finest request more time. It keeps the existing capacity and streaming controller. The calibrated control, full geometric reference, tile-only and grain modes have different valid purposes. A flat patch is an approximation to the canopy distribution. It cannot predict the blade hiding a particular soil pixel.

### Texture detail and temporal checks

Read granularity.html as a second, independent A–F experiment. The material-only views use the same .30 leaf-normal setting across all variants to isolate the additional suppression term. For the nine views the mean of the per-view ratios of local linear variance was 1.007 for tile B against control A, 1.105 for grain C against B and 1.110 for complete E against A. These use common 8 × 8 blocks with vegetation. Maximum E versus A change in mean RGB norm was 0.000715 and maximum coverage difference was 0.265 percentage points. The 2048² F versus 1024² E maximum differences were below 0.000002 in mean color norm and 0.000006 in fractional coverage. The filtered tails match exactly at every shared resolution. Very small differences between replays can reflect streaming.

In the grazing comparisons the projected tile and grain alone left prominent dark geological cracks. Normal and micro-occlusion attenuation reduced the green-rock effect while keeping the cliffs and broad terrain form. On the separate steady-motion GPU path A through F took 8.335, 8.478, 8.660, 8.647, 8.684 and 8.696 ms median respectively. These direct sampling controls test visual alternatives and have different timing labels from the baked A–F study.

On returning to the same oblique view, the mean absolute difference after reversing display gamma was 0.01918 for A and 0.01867 for E. Longer settled holds measured 0.00630 and 0.00594. These values include lighting, jitter, changes in residency and temporal history. The fixed grain coordinates alone passed shared-face and parent checks. Rendered motion still shows the thinning of individual grass and some temporal detail. I saw no abrupt geological ring in the sampled ascent and descent. The flight and original PNGs remain the visual check.

### Automatic material hierarchy

P14b and P7a both held 86.71–87.99% mean effective coverage in the 13-level forced test with geometry disabled. Maximum step was 1.273 percentage points, between levels 10 and 11. Small sample regions may fall within a single coarse granule. Early parent samples retained at least 87.05%. Exact viewport support at the finest request reached 24.75% and 26.50% respectively. On the independent grazing, ridge, horizon and Vista poses the equivalent area over resolved terrain was 92.31%, 89.96%, 89.56% and 87.21%. These figures include changes of eligible surface and angle.

### Matched density sweep with automatic selection

The same sixty one-square-metre cells were present at all four ranges for each density and camera orientation. Both distant columns had zero geometry contribution. The table gives percent apparent cover, with each cell in overhead / oblique order. The overhead camera is about 11 m above the target for Near. The oblique Near range is 13 m. The other nominal distances are 37, 85 and 186 m.

| Density | Near | Middle | Far | Vista |
|---|---:|---:|---:|---:|
| 0% | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 10% | 10.72 / 36.89 | 12.53 / 41.78 | 12.54 / 35.60 | 12.80 / 36.21 |
| 25% | 25.95 / 72.30 | 29.32 / 75.86 | 28.46 / 66.44 | 28.94 / 67.24 |
| 50% | 47.16 / 92.09 | 49.65 / 92.29 | 48.34 / 88.88 | 49.22 / 89.33 |
| 75% | 62.31 / 97.53 | 63.30 / 96.94 | 62.65 / 96.42 | 63.85 / 96.59 |
| 100% | 74.64 / 99.16 | 74.47 / 98.57 | 73.13 / 98.88 | 74.36 / 99.05 |

The ground remains visible from overhead at production density. Across the meadow the canopy looks nearly continuous. At full density the greatest difference from near in mean linear albedo was 0.04110 overhead and 0.01819 oblique. The largest discrepancy in coverage from the near reference was 5.85 percentage points at 25% density and 85 m oblique. For individual RGB channels, linear shaded results, exposed fractions, pixel counts and the density graphs, use the two matrix pages and tables.md. The oblique 186 m view had only 542 visible samples at full density. The model is calibrated for this collection, and the error at lower density should be considered when authoring another meadow.

### Generation under load

The wider-area stress run at 599fd883 keeps identical camera paths across modes. At each of thirteen physical levels it moves between three positions to generate new work. The viewing distance grows with pitch. At LOD 12 baseline geology generated 13,979 pages, compared with one in the fixed-camera trace. Read throughput.html for the per-level plots and throughput.json for the full timings.

| Path | LOD 5 ns/page | LOD 5 million pages/s | LOD 5–9 ns/page | All levels ns/page |
|---|---:|---:|---:|---:|
| Geology | 61.05 | 16.38 | 72.08 | 49.76 |
| Detailed 2048 | 73.61 | 13.58 | 84.99 | 61.46 |
| Reduced 1024 | 69.40 | 14.41 | 80.81 | 59.65 |
| Full statistical grain | 66.99 | 14.93 | 78.46 | 56.31 |
| Coarse variation | 66.25 | 15.09 | 76.28 | 56.05 |
| Automatic | 67.14 | 14.90 | 78.04 | 60.17 |

These are total GPU generation durations divided by generated pages in batches of at least 512. At LOD 5, detailed projection added 12.56 ns/page over geology. At levels 5–9, switching from detailed projection to procedural grain reduced that combined cost by 7.7%. Switching from reduced projection saved 2.9%. The all-level comparison is sensitive to the number of fine pages admitted, and the small incremental differences vary with load. On the fixed camera a 0.028 ms composition penalty would offset 6.6 ns/page of generation savings at roughly 4,200 generated pages per frame. This is only a scale estimate combining different views. Neither a universal crossover nor uniformly faster frames can be inferred. The measured frame gain over the original on-screen projection comes largely from avoiding those repeated direct texture and instance operations.

### Reference limits and optional soil influence

The geometric reference in granularity.html requests a 320 m draw radius and starts thinning at 270 m. Initially the standard ten-page discovery radius stopped at 156.25 m. For the second reference I increased discovery to 22 pages, the surface pool to 2,048 pages, preparation to 64 pages per frame and cube admissions to 1,024 per frame, only in that capture. Both runs use at most 1,048,576 candidate patch slots. The expanded comparison replaces the original reference in the gallery. The first capture and both receipts remain available.

In the expanded reference the top-down, oblique and grazing views measured 74.1%, 85.2% and 89.2% visible geometric coverage in the vegetation subset at 34 m. At 90 m the corresponding fractions were 68.7%, 61.5% and 74.7%. At 250 m the finite admission capacity was still under pressure. These fractions fell to 25.9%, 0.4% and 64.2%. The grazing camera also sees nearby blades in the foreground. Do not treat the 250 m geometric capture as a full-density truth image. Use the near-field survey for calibration. Compare the horizon material to the geometry-disabled masks, parent series and actual ascent. The persistent material remains available after the geometry has disappeared.

The optional 35% soil influence changed no mask samples across nine pairs. Mean absolute unlit channel differences ranged from 0.000005 to 0.000049. The lit display differences were 0.00113 to 0.01010 after reversing gamma. Minor residual differences include independent streaming and jitter. This setting is an artistic adjustment separate from GI. The production preset leaves it off.

### Remaining risk

The historical 0x887A0006 device hang has no proven root cause. DRED is enabled on these launches. Device loss did not recur during the reported campaigns. The reference range, finite page budgets, temporal differences, color calibration error, approximate diffuse transport and lack of new foliage shadow casters are the main qualifications on the visual results. The study used Native DX12 Release on one RTX 5070. CUDA, other GPU families, packaging and distribution were outside this run.

### Delivery checks

The editor and suites were built from 599fd883. Later test, review and documentation changes do not change the executable or its shaders. NativeVoxelTests passed 537 tests, EditorShortcutTests passed 47 and TerrainEditingTests passed 18. The CPU footprint and periodic tile checks, four foliage checks, volume planner, field and asset round trips, surface tests, shader trace equivalence, signed grain checks and both offline library audits passed. The review audit verified the two surveys, geometry eviction, mip provenance, input traces, persistence and matched routes. The offline browser check exercised eight pages including the proof and timing charts, image comparisons, navigation and video metadata. The H.264 review decoded all 241 frames.

In S07 reports see check-complete.log, final-review.log, audit.json and browser-check.log for checks. The main run logs are qualification.log, study.log, scale.log and expanded.log. Each linked run keeps its original files. The older check-evaluation.log records the initial missing standard library include in the standalone tile test. The rerun in check-complete.log supersedes it.
