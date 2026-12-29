# CPU hierarchy comparison

[Interactive frames and heatmaps](scheduler.html) · [Algorithm and invariants](hierarchy/algorithm.md) · [Window data](hierarchy/stats.csv) · [Strict convergence at frame 146](validation/tail.md)

The original CPU scheduler and two experimental CPU policies used the identical audited Mountain path, P7a and P14b, 512 MiB, 8× tiling, 1 texel/pixel, 4,096 grants, a 1280 × 720 target and delayed full-resolution feedback. Each policy has one timing pass per shader and a separate visual pass. These are frame-indexed stress windows with probes, independent of the [real-time GPU flight](flight.html). The private chain walk adds CPU work, separately reported. Near refers to visible terrain closer than 5 m.

| P7a CPU policy | Exact at rest, mean | Mean deficit at rest, levels | Rapid uncovered | Rapid exact | Rapid new complete chains/frame | Rapid CPU planning |
|---|---:|---:|---:|---:|---:|---:|
| Original | 76.81% | 1.278 | 28.69% | 25.17% | 1,297 | 48.21 ms |
| Proximity | 71.70% | 0.883 | 21.18% | 8.77% | 3,277 | 102.56 ms |
| Hybrid | 71.78% | 0.719 | 21.05% | 9.82% | 2,918 | 86.32 ms |

The rapid window covers 12 large steps following 24 approach steps. The gallery also includes stops, turning, the return and excavation. The P14b coverage and chain counts agree to the displayed precision. Both hierarchy strategies spent more pages on complete support, reduced holes and sacrificed fine detail on fast steps. At rest the hybrid reduced the mean deficit while leaving a small tail of non-exact pixels. The original held near exact from frame 129 and global exact from frame 146. By frame 224 proximity and hybrid still had 233 and 238 non-exact pixels respectively out of 921,337 and replaced 251 and 254 slots. Their pending counts were both zero for that retired request list.

A chain is a direct key with all trilinear ancestors ready after publication. A shared new ancestor may satisfy multiple chains. Chain count alone poorly predicts what the current screen displays with two frames of feedback delay. The original late tail includes newly visible keys after initial refinement has exhausted its backlog. Eliminating level barriers alone cannot remove the visibility delay. No prediction was enabled.
