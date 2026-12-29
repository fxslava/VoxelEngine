# Geological streaming decision

**CoverageFirst with P14b is approved for production. P7a remains available.** The visual review accepted P14b’s changes to sediment morphology. CoverageFirst keeps the requested density during motion and prioritizes coarse support before finer detail. This decision supersedes the earlier [speed-oriented review preset](handoff.md). It does not imply bitwise equivalence or a guaranteed frame time.

## GPU ownership and ordering

The native DX12 geological stream is GPU-driven. The CPU records a fixed dispatch sequence and sets a scalar page ceiling. The GPU decides which pages to generate from the current G-buffer, before lighting in that same frame. The [original CPU demand path](feedback/audit.md) remains a separate control.

| Stage | Owner | Work and dependencies |
|---|---|---|
| Setup | [CPU](../../src/material/materialPass.h) | Supply camera, frame, field updates, reset state, physical capacity, strategy and budget. Bypass CPU demand readback and atlas planning. |
| Feedback | [GPU](../../src/shaders/w6Feedback.hlsl) | Select one original pixel per 8 × 8 tile with full-resolution derivatives. Cycle through all 64 offsets on full tiles. Expand filter taps, reject local duplicates, deduplicate wide keys globally and compact with wave prefixes. |
| Residency and priority | [GPU](../../src/shaders/geoPlan.hlsl) | Merge retained and current requests, expand support, probe the resident directory, pin hits and rank misses. CoverageFirst uses zero motion bias. |
| Allocation | [GPU](feedback/architecture.md) | Scan bucket counts, pair selected misses with free or eligible victim slots and emit mixed-level jobs. The grant is bounded by the ceiling, miss count and available slots. |
| Generation | [GPU](../../src/shaders/geoPublish.hlsl) | Write indirect arguments from the grant. [Bake](../../src/shaders/geoBake.hlsl) fills the payload and height planes. |
| Publication and repair | [GPU](../../src/material/geoStream.inl) | Rebuild the public directory from committed owners, deduplicate affected neighborhoods, then run indirect gradients and AO before [lighting](../../src/shaders/w6Lighting.hlsli). |

**CPU dependencies.** UAV barriers and resource transitions order the direct queue. No same-frame host wait, PageID transfer or CPU job upload separates gathering from publication. After Present, [graphics ring reuse](../../src/rhi/device/graphicsDevice.cpp) can block on the incoming slot’s fence. Once retired, the [controller](../../src/material/streamPolicy.h) reads four 64-bit GPU timestamps and one 32-bit page count, **36 bytes** in total. This updates a later grant without a dedicated fence. The demo HUD adds 12 bytes of sampled coverage counters. Optional benchmark tracing copies additional diagnostic counters, distance bands or heatmaps. These do not drive admission.

## Measured Mountain flights

[Interactive graphs](flight.html) · [Raw intervals](flight/frames.csv.gz) · [Summary](flight/summary.csv) · [Method and audited route](flight/README.md)

One 15-second moving trial per configuration on the RTX 5070 used 8× tiling, 512 MiB, 0.5 texel per pixel and full-resolution diagnostics. VSync and frame limiting were off. FPS measures editor cadence. Valid coverage includes fallback. Exact coverage uses the original unbiased request. Both weight visible terrain by elapsed time.

| CoverageFirst | FPS | 1% low | Wall P99 | Valid | Exact | Within 600 µs |
|---|---:|---:|---:|---:|---:|---:|
| P14b · 1080p | 275.5 | 135.7 | 6.98 ms | 99.9979% | 77.9% | 77.7% |
| P7a · 1080p | 257.6 | 122.6 | 7.30 ms | 99.9977% | 68.9% | 67.5% |
| P14b · 1440p | 199.2 | 126.8 | 7.10 ms | 99.9987% | 41.6% | 58.5% |
| P7a · 1440p | 198.2 | 127.7 | 7.09 ms | 99.9987% | 38.3% | 56.7% |

The soft 600 µs target covers Bake and repair only. P14b generation P95 reached 1.32 ms at 1080p and 1.54 ms at 1440p. All four flights recorded zero error flags. A single trial cannot establish a repeatable advantage at 1440p.

**Visual evidence.** [Matched live demos](demonstrations.md) 2 and 5 share the executable, camera and flight hashes in the [playback receipts](playbacks.jsonl). They recorded no RGB frames. The earlier [matched RGB and heatmap gallery](adaptive.html#visuals) compares Legacy and MotionAdaptive at 720p on a separate route. It provides visual context only.
