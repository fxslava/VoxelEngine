# Wave 11.1 qualification on Intel UHD Graphics 630

**GO for manual evaluation on the tested workstation. Hold release and integration for acceptance.** The automated runs found no invalid page requests or unresolved coverage in either moving sweep. The principal limits are the scene-dependent frame time, transient replacement of cached geometry at changes of partition and the absence of a human pointer and feel test.

## Scope

The native Release binary at `8549942d346b3cc340c4d60c20a8bc6010a171b8` was evaluated against Wave 11 `80489060206020ddd7cb58b439207f3d7e15df41`. The remaining changes are evaluation tools, launchers and documentation. DX12 used the Intel integrated profile, look 9, quality 2, EV 0, VSync off, fixed replay, 1280 × 720, with grass off except the explicit grass runs. The two editor event replays used the interactive viewport. All device tests were serialized. See [reproduction](w111-sections.md) and [streaming contracts](w111-section-streaming.md).

| Area | Assessment | Evidence |
| --- | --- | --- |
| A · Manipulation | GO | Editor-queued panel, button, pointer and camera input in frontal and oblique views. Both directions captured the handle. No camera movement or paint revision during drag. The brush retained a stroke across the center handle. Recenter, disable, world stability and fly-through checked. |
| B · Clipping | GO for tested cuts | The cave mouth, a separate solid, an enclosed hollow, X/Y/Z cuts, retained sides and post-excavation cap were inspected. The CPU reference exercised 73,728 corner reads and 24,576 orientation checks across 256 cases. |
| C · Streaming | GO with measured transients | No invalid IDs, missing coverage or material feedback overflow during both sweeps. Feedback remained live. Delayed observations were filtered by the current plane. |
| D · Editing | GO | Six operations on all axes, interpolation, seams, undo, redo, migration and save. Independent reconstruction exactly matched 1,056 color and 895 mineral pages from the editor save. Two moves with a 128-page atlas evicted 256 field pages. |
| E · Qualification | GO for evaluation | 498 native tests passed. Debug-layer DX12 mesh tests passed for five vertex layouts. The grass tint change triggered 1,692 tint updates without geometry regeneration. The vegetation edit changed 9 of 1,024 regions. |

## Frame times

Each value is median / P95 / maximum in milliseconds. Graphics spans cover the timestamped Direct3D queue. Fixed camera rows use frames 50–122. Sweeps use 55–126. The two timing-only rows omit screenshot readbacks. All other rows include scheduled captures. A single run describes these paths, without implying a platform-wide speedup.

| Scene and view | Wave 11 GPU | Wave 11.1 GPU |
| --- | --- | --- |
| Mountain, inactive | 98.55 / 108.18 / 111.99 | 95.28 / 97.72 / 98.29 |
| MountainCaves, inactive | 122.14 / 131.20 / 134.30 | 112.48 / 114.23 / 114.96 |
| Mountain, stationary section | 100.96 / 111.30 / 111.68 | 44.14 / 62.12 / 63.90 |
| Mountain, moving section | 102.86 / 135.65 / 138.29 | 41.28 / 72.87 / 73.79 |
| Mountain, timing only | — | 40.27 / 73.65 / 75.11 |
| MountainCaves, timing only | — | 69.43 / 114.52 / 117.68 |

The Wave 11 diagnostic overlay did not clip terrain. Wave 11.1 removes covered material work and shades the diagnostic cut independently. The final stationary cap took 1.305 ms median. The earlier local MC table variant ran at about 220 ms for the cap alone. The shared lookup and two density snapshots occupy 6,787,072 bytes at 1,536 slots, allocated on first use and retained for reuse. Disabling restores normal rendering. The Mountain inactive frame matched the baseline pixel for pixel. MountainCaves differed by less than 0.00001 on a 0–255 mean absolute RGB scale at frame 125.

## Continuous movement without screenshots

| Metric | Mountain | MountainCaves |
| --- | --- | --- |
| Main frame ms, median / P95 / max | 41.09 / 73.93 / 75.56 | 70.66 / 115.02 / 118.09 |
| Vista CPU ms, median / P95 / max | 0.675 / 1.190 / 3.367 | 0.524 / 1.938 / 2.954 |
| PageID CPU ms, median / P95 / max | 0.052 / 0.081 / 0.110 | 0.049 / 0.073 / 0.150 |
| PageID GPU ms, median / P95 / max | 0.105 / 0.131 / 0.144 | 0.130 / 0.143 / 0.158 |
| Cap GPU ms, median / P95 / max | 1.283 / 1.552 / 1.754 | 1.065 / 1.277 / 1.366 |
| Requested leaves, median / peak | 276 / 289 | 220.5 / 269 |
| Rejected roots, median / peak | 1,064 / 1,064 | 1,317 / 1,502 |
| Resident geometry, median / peak | 362 / 376 | 282 / 374 |
| Feedback IDs / clipped late / invalid | 777 / 6 / 0 | 2,014 / 33 / 0 |
| Fills / evictions / refreshes | 106 / 106 / 89 | 123 / 16 / 82 |

The bounds rejection control retained clipping and both feedback producers. In the captured Mountain sweep, enabling Vista rejection changed median Vista time from 0.653 to 0.450 ms and GPU time from 39.39 to 41.28 ms. It changed the geometry budget distribution and caused extra replacements at partition transitions. At frame 85 the visual difference was confined to the upper terrain. Both controls had a valid cap. The evidence supports consistent demand filtering, without showing that Vista alone fixes every rendering problem.

The ten-reversal stress case traversed Z 15.25–16 m. Counts stabilized at 482 fills and 60 evictions by frame 120 through the last reversal at 164. On deactivation, parent coverage was immediately available on both recorded sweeps. Final visible counts settled at 191 and 299 after 18 and 8 frames respectively. Recovery captures can differ from a cold start during temporal lighting and refinement. The saved field values were checked independently of pixel differences.

Manual review should concentrate on feel during frontal and near-parallel drags, distant LOD transitions and the slower cave views. The interactive checks inject editor events. They do not measure physical input latency. The high-percentile cave timing does not support a claim of sustained 30 or 60 FPS. The original scenes and all prior evidence remain separate from the standalone evaluation save.
