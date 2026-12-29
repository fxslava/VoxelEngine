# RTX 5070 feedback measurements

[Interactive comparison](../feedback.html) · [Window data](windows.csv) · [Distance bands](distance.csv) · [GPU implementation](architecture.md) · [Original path](audit.md)

**Same-frame GPU planning sharply reduced the CPU frame duration and kept more of the view covered in flight.** Sparse sampling also reduced GPU planning work. The original GPU 8× policy kept replacing pages in a stationary view. The later MotionAdaptive runs reached sustained exact residency with both generators.

## What was compared

The [20 receipts](receipts.json.gz) cover Mountain at 1280 × 720, native DX12 Release, 512 MiB, 8× material tiling, refinement 5, 1 texel per pixel and a maximum 4,096 generated pages per frame. The RTX 5070 logs report VSync off and no frame limiter. The paired generator choices were P7a and P14b. Each shader and feedback configuration has one timed route and one separate visual route. The percentiles describe frames within those routes. They do not measure variation across repeated runs.

**Original** uses full-resolution GPU Gather, an older retired PageID list and the production CPU planner. **GPU 1× through 8×** all use Legacy GPU priority, current-frame demand, full ancestor support, indirect generation and a rebuilt flat directory. A reduction of 8× takes one screen sample per 8 × 8 tile, or 14,400 samples instead of 921,600. Material tiling stays fixed. Full-resolution coverage inspection remains active in every comparison.

## Cold start

These P7a values cover timed frames 1–224. Stage costs are means in milliseconds. The frame columns give medians in milliseconds. The final column is the first frame from which all visible terrain stays exact through frame 224.

| Path | Gather + compact | Plan CPU | Plan GPU | CPU frame | GPU frame | Sustained exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.212 | 32.364 | — | 39.075 | 1.495 | 146 |
| GPU 1× | 0.149 | — | 0.923 | 2.988 | 2.743 | 122 |
| GPU 2× | 0.079 | — | 0.816 | 3.131 | 2.638 | 193 |
| GPU 4× | 0.045 | — | 0.647 | 2.897 | 2.495 | Unreached |
| GPU 8× | 0.028 | — | 0.476 | 2.548 | 2.216 | Unreached |

For P7a, moving from GPU 1× to 8× reduced mean unique direct requests from 169,161 to 40,066. Gather plus compaction fell by about 81%, while GPU planning fell by 48%. The GPU frame median stayed above Original. The CPU frame median includes any wait for a reused graphics ring slot. CPU and GPU intervals overlap, so adding them would double-count time.

P14b showed the same distinction between average coverage and convergence. At GPU 8×, 81.97% of visible pixel observations were exact over the cold window versus 72.30% at GPU 1×. Yet only 1× sustained full coverage by frame 123. A high average can hide a small persistent set of misses.

In the separate [aggregation comparison](aggregation.csv), workgroup duplicate elimination cut mean full-resolution compaction from 0.217 to 0.110 ms over 224 still frames. At 8× the corresponding values were 0.0186 and 0.0194 ms. This pair offers no evidence of a compaction saving at 8×.

## Moving coverage

P7a rapid flight covers timed frames 249–260. Each percentage is weighted by visible terrain pixels.

| Path | Exact | Fallback | Uncovered |
| --- | ---: | ---: | ---: |
| Original | 25.17% | 46.13% | 28.69% |
| GPU 1× | 17.21% | 82.79% | 0% |
| GPU 8× | 19.06% | 80.79% | 0.16% |

The gain came primarily from fallback. On extended flight, frames 261–308, P7a uncovered coverage was 11.61% on Original, zero on GPU 1× and 0.15% on GPU 8×. During the separate rotation trial, the corresponding values were 34.20%, zero and 0.15%. The visual route supplies the stop, rotation, teleport and excavation windows. It includes image capture overhead and different camera events. Its frame numbers are local to that route.

## Why the long stationary check matters

The [Legacy GPU holds](long.csv) and [adaptive holds](../adaptive/long.csv) share the same stationary camera signature. All four 8× trials ran for 4,352 frames. The table uses the [Legacy frame log](long-frames.csv.gz) and [adaptive frame log](../adaptive/long-frames.csv.gz) for the actual final 64 frames, 4,289–4,352. The `exact_4096` field in the Legacy summary ends earlier.

| Policy and shader | First sustained global exact | Last publication | Exact in final 64 | Evictions in final 64 |
| --- | ---: | ---: | ---: | ---: |
| Legacy GPU P7a | Unreached | 4,352 | 99.8495% | 2,123 |
| Legacy GPU P14b | Unreached | 4,352 | 99.8494% | 2,107 |
| MotionAdaptive 600 µs P7a | 1,201 | 1,216 | 100% | 0 |
| MotionAdaptive 600 µs P14b | 1,137 | 1,152 | 100% | 0 |

Legacy gives every resident owner aged 64 frames or more the same eviction band. Sparse sampling and jitter can leave useful pages untouched longer than one sampling cycle. Under pressure those pages compete with much older owners. The adaptive planner separates older owners into logarithmic age bands, preserving the finest-first dependency rule within each band. This changes eviction priority and leaves the pending-request lifetime unchanged.

The adaptive configuration eliminated the observed stationary churn. Motion bias stayed zero throughout both holds, so a relaxed target cannot explain the result. The runs also changed admission policy and used a 600 µs generation budget. P7a peaked at 386,377 of 419,328 slots and never evicted. P14b reached capacity and evicted 9,608 pages before settling. Only P14b exercised replacement in the adaptive hold. These runs establish convergence for the combined configuration. They do not isolate the effect of logarithmic retention alone.

## Counters and safeguards

- **Timing.** Gather includes clearing the request table. Original combines gathering and deduplication. The speedup column compares that cost with split Gather plus Compact. GPU planning includes the indirect argument setup. Publish covers the directory update. Bake and Detail are separate GPU scopes. The reported cold milestone milliseconds combine prior CPU frame durations with the current GPU end offset. They are distinct from the retirement clock used in the long-run summaries.
- **Work.** Requests count compact direct keys. Hits count ready direct requests at planning time, using retired feedback on Original and current demand on GPU. Generated includes required support. Retained reports the CPU deferred queue on Original and attempted absent misses on GPU, before the latter's capacity drops. These are different populations. Evicted counts displaced owners. GPU traces return no raw PageIDs. The timed diagnostic transfer is 9,380 bytes per GPU frame versus 4,203,540 bytes on Original, including its 4,194,304 raw key bytes. Gallery heatmaps add transfer on selected frames.
- **Coverage.** Exact means all requested taps are resident. Fallback includes fine-only resolution and coarser substitutes. Uncovered means no valid result. Near combines 0–2 m and 2–5 m. Mean mip deficit excludes uncovered pixels. Within two uses only coarse fallback pixels as its denominator. Empty bands have no estimate.
- **Independent audit.** The performance matrix ran with the ownership audit disabled. [Three separate P7a captures](audit_runs.csv) enabled `ISOLITH_GEO_AUDIT=1`. The GPU checked each live slot's directory mapping and immediate parent taps after publication. Across 914 frames the combined error field stayed zero, with 436,544 and 498,176 evictions in the two Legacy captures. The adaptive pilot had no evictions. Zero error flags do not imply exact visible coverage. The audit checks resident integrity and is independent of convergence.

Run `python -B feedback/audit_runs.py <reports/rtx5070>` from the research directory with the original capture folders and adjacent private runtime shader copies. The [checker](audit_runs.py) validates receipt settings, logs, grants, occupancy, coverage totals and hashes against the saved CSV. It launches no renderer.
