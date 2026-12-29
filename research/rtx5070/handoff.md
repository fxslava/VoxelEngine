# ISOLITH • RTX 5070 handoff

[Six visual demonstrations](demonstrations.md) · [Continuous flight graphs](flight.html) · [Results and controls](report.html) · [Matched visuals and heatmaps](adaptive.html) · [Reproduction](workflow.md)

## Decision for manual evaluation

**Use P7a, MotionAdaptive, 512 MiB and a 600 µs generation target** for a single flight preset across both resolutions. Use 0.5 texel per pixel at rest, 8× linear feedback reduction, refinement 3 and 8× tiling. The priority is smooth movement and broad coverage. [Launch P7a](LaunchP7aFlight.cmd) or [launch accepted P14b](LaunchP14bFlight.cmd) in the held slot. They share [FlightSettings.txt](FlightSettings.txt). Close one before opening the other. The manual viewport follows the editor window. The headless benchmark alone fixes dimensions and time progression.

The [screen](flight/README.md) retained the fastest policy and the strongest full-density alternative. All ten flights exceeded 99.997% time-weighted valid coverage and reported zero flagged frames. The original unbiased target reveals a substantial tradeoff. MotionAdaptive relied on fallback across most of the view during rapid motion. CoverageFirst restored more fine detail, with many more generation overruns. See the [complete summary](flight/summary.csv) for 0.1% lows, all percentiles, threshold counts, deficits and recovery.

| Resolution | Generator | Strategy | FPS | 1% low | Wall P99 / max ms | Within 600 µs | Exact | Recovery to 95% |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 1080p | P7a | MotionAdaptive | 320.6 | 136.5 | 6.84 / 8.01 | 96.8% | 6.7% | 200 ms |
| 1080p | P14b | MotionAdaptive | 331.0 | 145.7 | 6.40 / 7.59 | 97.6% | 6.5% | 200 ms |
| 1080p | P7a | CoverageFirst | 257.6 | 122.6 | 7.30 / 15.15 | 67.5% | 68.9% | 2 ms |
| 1080p | P14b | CoverageFirst | 275.5 | 135.7 | 6.98 / 8.42 | 77.7% | 77.9% | <1 ms |
| 1440p | P7a | MotionAdaptive | 235.1 | 125.5 | 7.38 / 9.12 | 81.6% | 4.2% | 214 ms |
| 1440p | P14b | MotionAdaptive | 227.1 | 75.0 | 8.62 / 44.07 | 85.1% | 5.4% | 204 ms |
| 1440p | P7a | CoverageFirst | 198.2 | 127.7 | 7.09 / 9.65 | 56.7% | 38.3% | <1 ms |
| 1440p | P14b | CoverageFirst | 199.2 | 126.8 | 7.10 / 9.25 | 58.5% | 41.6% | 3 ms |

P14b MotionAdaptive led 1080p. At 1440p its frames 1,189–1,192 at 4.64–4.76 s lasted 39.29–44.07 ms. CPU frame durations were 39.02–40.14 ms, GPU spans 3.48–3.62 ms and generation only 39.74–49.38 µs. That points to a host-side stall. The trace cannot attribute it to a particular system or to P14b. All four spikes remain in the graphs and lows. P7a MotionAdaptive had zero frames over 10 ms in both runs. Its generation P95 still reached 900 µs at 1440p. This is a conservative review choice, with no production default change.

## Architecture and evidence

- The application default remains P7a with the original CPU scheduler. The [frozen standalone comparison](comparison.csv) recorded 772.304 µs for P7a and 379.056 µs for P14b at 8,192 pages. P14b's sediment changes have visual acceptance. The [roughly 100 FPS reference](adaptive/fps.md) is consistent with the older half-density stationary CPU control. No trace identifies the observed session uniquely.
- The [validated camera](validation/trajectory.html) uses composed density, two-sided rays and swept clearance, including cave-air controls. Penetrating runs remain [diagnostic only](pathological.html). At the stationary view equal Halton phases had stable depth and ownership. Fixed phase eliminated the late repeats at 256 MiB. Increasing to 512 MiB also removed late repeats with cycling jitter in that test. The [pixel audit](validation/pixel-results/README.md) found no surviving back-facing winners or persistent depth ties. Vista remains enabled.
- [Reactive controls](streaming.md) reached strict exact at frame 146 for 4K through 64K. Newly visible keys and two frames of feedback delay contributed to the [tail](validation/tail.md). The [CPU hierarchy experiments](scheduler.md) generated mixed levels together but cost substantial host time.
- The [GPU path](feedback/architecture.md) directly samples one original pixel per tile on a scrambled Bayer cycle and retains full-resolution derivatives. GPU compaction, pending retention, support expansion, priority bins, allocation, indirect mixed-level Bake, directory scatter and neighbor repair run on one ordered queue. Legacy, ProximityFirst, CoverageFirst and MotionAdaptive share those resources. No raw PageID readback or predictive scheduling. GPU Legacy and the original CPU scheduler are distinct controls.
- [Adaptive control](adaptive/notes.md) reads 36 bytes of retired page-count and GPU timestamp data with no extra fence wait. The estimate reserves 15 µs and targets 78% utilization, with faster response to overruns and limited grant growth. MotionAdaptive uses translation, rotation and estimated projected speed to relax the target continuously. Full-resolution unbiased metrics remain available. The [feedback comparison](feedback.html) and adaptive gallery use 1280 × 720, 1 texel/pixel and frame-indexed camera scripts. No screenshot stalls enter continuous-flight FPS.

## Remaining issues

The generation target is a soft budget. The earlier P14b 2,000 µs sculpt gallery had [one flagged frame](adaptive/failed-sculpt.csv) with zero admissions and 3,338 holes. The clean repeat did not identify its cause. Publication has no rollback after an unexpected scatter fault. The legacy GPU policy also churned under sustained sparse sampling. The [long adaptive holds](adaptive/long.csv) reached full unbiased stationary detail at frames 1,201 and 1,137 for P7a and P14b. Those results cannot isolate the effect of age bands from changes to admission.

## Local review

Branch `research/geology-evolution-rtx5070` is held in S03. Keep its three worker branches, the sparse integration checkout, private runtimes and reports/rtx5070 raw evidence together. The original develop branch has no research merges. The [workflow](workflow.md) describes the slot lock, resolved inputs and separate Build, Audit, Screen and Finalists phases. [Flight methods](flight/README.md) specify timing, route, validation, resolutions and denominators. Each configuration has one flight. Rates are application cadence with diagnostic coverage enabled. Small differences cannot establish a repeatable advantage.
