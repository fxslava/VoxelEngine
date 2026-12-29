# Continuous Mountain flight

[Interactive graphs](../flight.html) · [Raw intervals](frames.csv.gz) · [Summary](summary.csv) · [Camera audit](../validation/trajectory.html) · [Prior matched visuals](../adaptive.html)

Each launch uses the same Mountain composition, 8× tiling, 512 MiB pool, 0.5 texel per pixel, refinement 3, 20 octaves, quality 2, preset 9 and direct 8× feedback per axis. The wide feedback key buffer uses shift 3 regardless of texel target. The two resolutions sample 240 × 135 and 320 × 180 pixels per frame before generating trilinear taps. Full-resolution diagnostic coverage and six distance bands are enabled, including the motion-adjusted and original targets. No captured images, overlay heatmaps, prediction, fixed simulation tick, VSync or engine frame limiter in these timing runs. The prior gallery has separate settings and routes.

[flight.py](../flight.py) binds the scene manifest and verifies every consecutive pair in the previously published corrected sweep, Mountain frames 312–372. These are the rapid segments, including the end of the ascent. Each edge passed the composed swept-volume test at 5 m. The [headless camera](../../../src/editor/qualificationFlight.h) checks the exact 61-point binary input before interpolating linearly along the certified polyline. A sinusoidal yaw spans ±0.85 radians over two turns, with pitch 0.65. The camera travels 1,501.84 m in 15 s, accelerating for 1.5 s, cruising at 111.25 m/s for 12 s and braking for 1.5 s. A 100-frame setup precedes movement and 2.5 seconds of recovery follow it. Flight position is a function of steady-clock elapsed time. The frame counts can differ. The [reducer](../flight_reduce.py) checks every recorded XYZ, yaw and speed against the continuous route.

## Reading the comparison

- One run per cell, reusing the P14b 1080p screening results. The screen compares the four GPU policies. Legacy here is the original GPU priority mode with the same time controller. The production CPU planner remains separate in the [feedback control](../feedback.html) because it cannot use the same GPU feedback and admission path.
- FPS is the reciprocal of mean camera-update wall interval in seconds. Instantaneous FPS is the reciprocal of each interval. Lows invert the mean of the slowest 1% and 0.1% of intervals, rounding counts up. P50, P95 and P99 use linear interpolation. Over-threshold counts are strictly greater. Only intervals starting in the moving 15 s enter the ranking. A crossing interval is kept intact. This is editor cadence, without a display presentation trace.
- GPU duration spans the earliest start and latest end of top-level graphics events including Scene, Thumbnails and Editor UI. Events come from the profiler ring eight frames later. The 600 µs target covers indirect Bake and gradient/AO repair. It excludes planning, publication, rendering and coverage probes. Compliance includes idle frames. Spikes remain in the raw line and statistics.
- Coverage fractions use visible terrain pixels weighted by elapsed time. Visible sky is excluded. Exact uses unbiased trilinear filtering, fallback includes valid partial and coarser hits, and deficit averages positive missing levels over covered pixels. Original and relaxed LOD metrics are retained in the frame CSV. Recovery starts at second 15 and requires at least 95% unbiased exact on every remaining frame. Blank means the threshold did not hold through the end. Flags count frames with nonzero combined feedback/planner errors including the stop.
- The [receipts](receipts.json) identify camera data, runtime, configuration and source captures. Raw files remain under the held slot's reports/rtx5070/flight directory. See the [handoff](../handoff.md) for reproduction and interpretation.

## Screening decision

[Original 1080p P14b screen](screen.csv) in descending order of mean FPS. Valid coverage exceeded 99.997% for every strategy. No moving frame exceeded 10 ms in these four runs.

| Policy | Mean FPS | 1% low | Wall P99 ms | Budget met | Exact | Mean deficit | Sustained 95% after stop |
|---|---:|---:|---:|---:|---:|---:|---:|
| MotionAdaptive | 330.97 | 145.69 | 6.40 | 97.58% | 6.54% | 2.025 | 199.94 ms |
| CoverageFirst | 275.47 | 135.71 | 6.98 | 77.73% | 77.92% | 0.167 | 0.04 ms |
| ProximityFirst | 273.32 | 139.66 | 6.70 | 70.88% | 72.97% | 0.582 | 0.92 ms |
| Legacy | 272.37 | 137.92 | 6.70 | 75.55% | 77.38% | 0.408 | 1.40 ms |

MotionAdaptive led in average rate, lows, wall P99 and generation compliance. It met the relaxed density target on 99.89% of visible pixel-time but relied heavily on fallback. CoverageFirst had the smallest original-resolution deficit and highest exact coverage. Its 1% low trailed the other two full-density policies slightly. Legacy and ProximityFirst offered no clear pacing advantage over MotionAdaptive and no clear detail advantage over CoverageFirst. The two retained policies represent different choices for that tradeoff. An immediate 95% recovery indicates the first stationary sample already met the threshold.
