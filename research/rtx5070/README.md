# ISOLITH geological generator · RTX 5070 qualification

[Visual player](demonstrations.md) · [Continuous flight graphs](flight.html) · [Engineering handoff](handoff.md) · [Adaptive scheduling](adaptive.html) · [GPU feedback](feedback.html) · [100 FPS reference](adaptive/fps.md)

[Open the interactive comparison](report.html) · [Hardware measurements](hardware/README.md) · [Editor runs](editor.csv) · [All 196 matched timing rows](comparison.csv) · [Intel archive](../uhd630/README.md)

Native DX12 Release on GeForce RTX 5070, driver 595.79, Ryzen 5 7500F, Windows x64, MSVC 19.50.35730, SDK 10.0.26100.0, Python 3.11.9. The source at research checkpoint `a842bfbb` matches `develop becd5279` under src. Subsequent research adds a camera audit, diagnostic shader variants and opt-in CPU and GPU scheduling policies. The production selection remains P7a and the original scheduler remains the default. No Generation 8 work.

[Camera clearance](validation/trajectory.html) · [Vista and PageID stability](validation/ownership.md) · [Reactive ceiling](streaming.md) · [Scheduler comparison and heatmaps](scheduler.html) · [Experiment notes](scheduler.md) · [Reproduction](workflow.md)

## Decision

**P7a remains the production default. P14b is the visually accepted experimental alternative.** The artist accepted its sediment morphology changes. Further testing is restricted to that pair. P7a retained close agreement with the frozen reference and processed 10.61 million pages/s at 8,192 pages. Among archived byte-exact variants, X4 outranked X6 here at large batches. The 8,192-page X4 median was within 1% of P7a. At 128 pages X6 still edged out X4. These claims concern the frozen workload and the tested device.

P14b reached 21.61 million pages/s, a 2.23× paired gain versus Ref. Its six-section comparison changes the shapes of the loose deposits and the fine structure on the light surface. The blind mean normal error was 6.33° with a worst boundary height jump error of 0.4074. P14, slightly faster at large batches, is superseded by P14b because of its center face switch. P12 led at 128 pages and also incurred a 0.4074 blind seam error. Neither high speed nor an exact pixel match alone decides acceptance.

P16 warrants particular care. Its 0.00693° blind mean normal error was close to P7a's 0.00665°, but it reproduced the historical coarse height error across a page boundary. Its worst seam error of 0.27782 compares with 0.000097 for P7a. The [blind audit](extrablind-quality.json) and [matched sections](plate-render.json) illustrate why mean errors and a few images cannot rule out rare defects. X4 and X6 reproduced Ref bytes on train, hold, blind, reserve, the replay batches and plates. Exactness here applies to sampled output on the same GPU.

## What transferred

These times include Bake, ordering and Detail. Each speedup is the median of same-round Ref time divided by candidate time. Intel used several campaigns with contemporaneous references. The absolute Intel Ref row is the frozen registry's original control. Ratios can differ from division of displayed medians.

| 8,192 pages | Intel ms | RTX ms | Intel speedup | RTX speedup | RTX M pages/s | Rank Intel → RTX |
|---|---:|---:|---:|---:|---:|---:|
| Ref | 56.321 | 0.845 | 1.000 | 1.000 | 9.69 | 39 → 41 |
| X6 | 53.505 | 0.826 | 1.051 | 1.024 | 9.92 | 20 → 27 |
| X4 | 53.560 | 0.780 | 1.051 | 1.084 | 10.51 | 19 → 13 |
| P7a | 50.355 | 0.772 | 1.118 | 1.094 | 10.61 | 11 → 12 |
| P16 | 40.165 | 0.551 | 1.397 | 1.535 | 14.87 | 6 → 7 |
| P14b | 31.817 | 0.379 | 1.768 | 2.230 | 21.61 | 1 → 2 |

* P7a's full site neighborhoods, tighter support bounds and cheaper noise hash paid off on both GPUs. Shared integer block keys in X4 transferred well. Morton lane order in X6 showed less gain on RTX. The 8,192-page RTX/Intel throughput ratio for P7a was 65.2×.
* P3's restricted cell and plane searches moved from 49th to fifth at 8,192 pages, from 0.914× to 1.584×. Reductions in geometric support have a quality cost. The ranking reflects the complete implementations and compiler paths, so it cannot isolate a single hardware cause.
* R5 moved from 17th to last. A 16-thread group iterates four slices, leaving half of a 32-lane wave unused. This is consistent with the measured 0.499× speedup. Work distribution should respect actual wave width. P5's bounded native-half arithmetic won at 128 pages on RTX and fell to 0.901× at 8,192. Conversion overhead and dependent chains deserve scrutiny before any use of FP16. See the [controlled probes](hardware/README.md) for issue, occupancy, divergence, memory and scalar/vector evidence.
* Across all 49 entries, rank correlations were 0.742, 0.720, 0.710 and 0.767 as batches increased. Close ranks are especially sensitive to noise. [comparison.csv](comparison.csv) gives descriptive 95% bootstrap intervals on RTX paired speedup, resampling ten mirrored blocks together 5,000 times. They characterize within-run variation only. No multiple-comparison correction or between-day inference.

## Measurement design

The [permanent replay](../../tools/evolution/README.md) uses all 49 archived source commits with AO 1, shader model 6.2 and native 16-bit types. DXC 1.8.2502.11 on the home machine differed from 1.9.2602.17 in the archive. All 99 normalized listings matched after removing shader hash, compiler ID and validator version. The [manifest](provenance.json) records hashes, versions and validation. Native machine code remains driver-specific.

Every batch used the original hashed job and field data. Two poisoned readbacks surround four discarded warm-up rounds and twenty timed rounds. A seeded shuffle starts each pair and its reverse finishes it. All candidates run in one submission per round with timestamp frequency 1 GHz. Compilation, validation, readbacks and fence waits stay outside the measured interval. The CSV rows numbered −1 and −2 are validation. No duplicate was dropped. These 3,920 timed dispatch sequences exclude all instrumentation, editor runs and additional QA.

The report preserves the historical approximate policy, with the original 20% exact and 80% approximate proposal budget unchanged. It shows a descriptive lower-is-better error score and the component errors separately. Screen for corruption, unstable output, loss of differentiation, seams and visually significant shape changes. The report uses the common RTX train set for comparisons across candidates and each original Intel quality screen for historical frontiers. [Quality pairs](quality-comparison.csv) additionally compare each shader to its device-local Ref on exactly the original Intel screen, p512 or p2048. The [plate renderer](../../tools/evolution/plates.py) shades six fixed sections of the GPU outputs. For example, [Ref](plate-Ref.png), [P7a](plate-P7a.png), [P16](plate-P16.png) and [P14b](plate-P14b.png) share the same camera and light.

## Editor qualification

Both scenes use the original Close pose, 1280 × 720, preset 9, quality 2, fixed replay, 8× tiling, 20 octaves and 64 MiB indirection. The 0.5 and 1.0 texel-per-pixel modes retain the Intel profiles' respective 2,048 and 4,096 page budgets, refinement 3 and 5, feedback shift 2 and 3. Both use both pool capacities. Pool comparisons within a density isolate capacity. Comparisons across densities include these budget changes.

Each of eight corrected configurations ran one shuffled pair of P7a and P14b. The [historical matrix](pathological.html) is diagnostic only. Each launch had a new GPU material pool and private preferences. Cold means the first 12 material frames, fill includes all 224 stationary frames, and warm covers the final 32 at the same pose. Cold and warm refer to the material pool. Driver and OS caches were left intact. A warm window can still have outstanding demand. The 24 slow moves and 12 rapid steps use the [validated terrain-following route](validation/trajectory.html). Another five frames retire timestamps. [Per-frame evidence](per-frame.csv.gz) and [receipts](receipts.json.gz) retain the data and raw file hashes. Visual launches are separate.

A frame counts as exact when every visible pixel's full footprint is resident. The reported first sustained frame stays exact through frame 224. A blank is censored at 224. Time uses the repository's [frame-aligned profiler clock](../../tools/w121_metrics.py), including CPU work from frame one through the GPU end of the qualifying frame. It excludes process startup before frame one. Bake cost is summed generation GPU µs / published pages. An additional column includes gradients and AO, including neighbor repairs. Zero publications leave cost blank. GPU percentiles linearly interpolate complete graphics spans across each phase. Flight coverage divides summed pixel counts by summed visible pixels. One run per pair member and short flight windows yield descriptive tails with limited precision. Coverage inspection and trace recording were enabled.

Every run checks the RTX device, field load, page accounting and the logged presentation flags. The launcher set ISOLITH_VSYNC=0. The device reported syncInterval=0, presentFlags=0x200, tearing enabled and frameLimiter=none. The frame count option ends the test. [NVIDIA settings](driver.json) showed no forced sync, active or idle FPS override in the queried profiles. The [read-only query](driver.py) uses the [NVIDIA driver settings definitions](https://github.com/NVIDIA/nvapi/blob/main/NvApiDriverSettings.h) and [NVAPI DRS interfaces](https://github.com/NVIDIA/nvapi/blob/main/nvapi.h).
