# Terrain contact shading, bloom and frame measurements

## Ambient occlusion

The shared deferred path runs these compute stages before lighting. The design follows the
[depth pyramid, horizon search and spatial denoising stages described by Intel XeGTAO](https://github.com/GameTechDev/XeGTAO#implementation-and-integration-overview).
The shaders here use the engine's world-position coverage flag, bindless resources and existing TAA.

1. `CineDepth0` transforms the five-target G-buffer's 32-bit world positions by the row-major DirectX view matrix. Positive view Z is depth in metres. Zero means no coverage. This avoids reading the depth-stencil target or losing precision near the far plane. Three reductions produce independent half, quarter and eighth-size depths. Each 2×2 footprint favours its farthest covered layer to reduce silhouette expansion.
2. `CineHorizon` reconstructs positions with the actual projection scale and Halton offset. The terrain G-buffer supplies geometric normals before material relief. Conventional meshes can supply their authored normal map in that target. The fitter in deferred lighting remains responsible for rock relief. Each rotated slice searches both directions using quadratically distributed offsets and selects a coarser depth at larger offsets. The projected world radius is capped at 192 pixels and fades below four pixels. Missing and off-screen samples do not block a ray.
3. For each half-slice, let `v` and `t` be the components of the receiver normal along the view vector and the signed slice tangent. The visible integral from the view axis to horizon angle `h` is `0.5 * (v sin²(h) + t (h − sin(h) cos(h)))`. The two sides use opposite tangent directions. Dividing by the unoccluded integral over the same slices keeps an unoccluded tilted plane at unit visibility. Distance falloff returns remote samples to the tangent horizon.
4. `CineAO` jointly filters and reconstructs full resolution with a 3×3 depth-, normal- and distance-weighted neighbourhood. Unsupported pixels retain unit visibility. At half width and height the sampled representative cycles across a 2×2 cell. With TAA enabled, frame-dependent search rotation and jitter are stabilized by the existing velocity-reprojected scene history. Disabling TAA freezes rotation and representative selection. Diagnostic mode also freezes those two sampling choices. There is no AO history to invalidate on edits, teleports, resizing or streaming turnover.

Use AO-only mode to inspect thin walls and rock contacts. White means unoccluded. Strength is already applied in the R16F result. Replace the short-range legacy horizon estimate in diffuse ambient shading when consuming this buffer. Leave solar visibility, emission and probe visibility independent. A single visible layer cannot reveal hidden occluders or distinguish every thin foreground edge. Half resolution can miss subpixel contacts. Bent normals would require storing directional visibility and coupling it to the sky or probe lookup. This implementation keeps scalar visibility to avoid a second directional approximation alongside the existing probes.

## Bloom

`CineBloomDown1` accepts linear HDR scene color. A normalized 13-tap reduction attenuates isolated bright samples by inverse square root luminance weighting. A soft knee extracts highlights in scene units. Threshold-free mode sends the full filtered result through the pyramid. Subsequent reductions omit thresholding and outlier suppression. Every upsample applies a normalized 3×3 tent, then blends with the finer level. The radius controls both footprint and the share of the coarser level. Anamorphic ratios above one widen the horizontal footprint, values below one widen the vertical footprint. All reads clamp to texel centres because the shared linear sampler wraps.

The upsample weights sum to one at each stage. A uniform threshold-free input therefore stays uniform as quality changes. The final RGBA16F `CineBloom` holds filtered radiance before user strength, exposure, tone mapping and display conversion. This preserves manual EV comparisons. The bloom-only diagnostic is useful for detecting ordinary terrain that exceeds a low threshold and validating editor overlay separation.

## Resource ownership and cost

These CS 6.2 entry points share the global root signature. All images are graph transients with one mip per resource. Each write transitions to a new read using the graph's whole-resource barriers. Separate textures allow ceil-divided dimensions for odd viewports and avoid simultaneous SRV/UAV access to the same subresource. No PSO recreation, GPU readback, extra fences or private persistent textures are required. The graph pool retains textures for reuse and fence-protected retirement.

For level area `A(i) = ceil(width / 2^i) × ceil(height / 2^i)`, AO requires `4 × sum(A(0..3)) + 2 × (A(0) + A(half ? 1 : 0))` bytes. Bloom requires `8 × (A(0) + 2 × sum(A(1..levels-1)) + A(levels))` bytes. For both effects together this gives the following logical payloads, excluding allocation alignment, retained targets and existing scene buffers.

| Viewport | Half AO and five bloom levels | Full AO and seven bloom levels |
| --- | ---: | ---: |
| 960×540 | 10.45 MiB | 11.20 MiB |
| 1920×1080 | 41.79 MiB | 44.78 MiB |
| 2560×1440 | 74.30 MiB | 79.61 MiB |

AO schedules six graph passes. Bloom schedules twice the number of selected levels. Each texture allocates one SRV, UAV and RTV through the current pool. At seven levels the two effects together use 20 textures, 40 shader-visible descriptors and 20 RTVs plus 5 KiB of frame upload space.

## Reproducing timing reports

Use a fresh directory per build, backend and fixed camera or motion script. Capture a Release run of at least 180 frames with profiling enabled and `--profile-dump <case-directory>/profile.csv`. Keep debug-layer checks, screenshots and stress diagnostics in separate runs. Preserve the resulting `profile.csv`, `profile.csv.frames.csv` and `engine.log` together in the case directory. For timing a specific edit sequence or flight, place the measured actions inside the final 120-frame ring. A terrain script that executes a lighting command and remains active emits dense lighting counters. Ordinary logging samples those counters every 30 frames.

```text
ROOT/{baseline,cinematic}/{dx12,cuda}/{540,1080,1440,travel,editing}/
```

Run `python -B tools/cine_perf.py ROOT --warmup 60` to write `Performance.md` and `Performance.csv`. Warmup is an absolute minimum frame index. Use identical rendering dimensions, geometry budgets, camera paths and timing instrumentation in baseline and cinematic builds. An uninstrumented older dump contains aggregate means and maxima only. The reader leaves unavailable frame percentiles blank.

Per-frame reporting uses the existing profiler ring, copied to disk only on explicit dump. The GPU frame spans the three top-level D3D12 zones. Incomplete frames awaiting a fence are excluded. Percentiles use nearest rank. Graph pass timings exclude the barrier before each pass. Lighting timestamps resolve on the next reuse of the fenced frame slot and overlap graph scopes. Compare the total GPU frame between runs instead of adding these nested measurements. CPU scene graph timing measures recording. The queue submission scope and Present are separate. Asynchronous CUDA activity can overlap graphics work and is excluded from that D3D12 span. Memory maxima are sampled, so rapid transients between log intervals may be missed.
