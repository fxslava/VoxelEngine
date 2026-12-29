# Stationary ownership and churn

Ten independent 224-frame captures, 1 texel/pixel, 8× tiling and 4,096 grants. [Method and definitions](../ownership.md) · [Pixel and depth controls](../pixel-results/README.md) · [Capture settings](../../owners.py).

**Changing subpixel samples explain the continuing turnover at 256 MiB in these captures.** The final 32 frames repeat exactly at a 16-frame interval in both scenes. Adjacent samples share about 82.5% of the union. Pinning one Halton phase while keeping TAA enabled raises that overlap to 100% and eliminates late regeneration. With cycling jitter and 512 MiB the feedback still changes but the pool serves it without further publication in this window. All late publications at 256 MiB with cycling jitter are regenerations following verified evictions.

Files named normal and depth use cycling jitter. Depth adds the per-pixel overlap probe. Fixed pins the first phase. P7a is used unless the filename ends in P14b. Links lead to summaries and one-based per-frame counts. Publications, repeats and evictions cover all frames. The last three columns use frames 193–224.

| Run | Published | Repeats | Evicted | Adjacent overlap | Lag 16 | Late published |
|---|---:|---:|---:|---:|---:|---:|
| [Mountain-256-fixed](Mountain-256-fixed.json) · [frames](Mountain-256-fixed.csv) | 402,491 | 6,202 | 192,827 | 100.000% | 100% | 0 |
| [Mountain-256-normal](Mountain-256-normal.json) · [frames](Mountain-256-normal.csv) | 858,945 | 407,561 | 649,281 | 82.500% | 100% | 113,982 |
| [Mountain-512-depth-P14b](Mountain-512-depth-P14b.json) · [frames](Mountain-512-depth-P14b.csv) | 452,500 | 51 | 33,172 | 82.500% | 100% | 0 |
| [Mountain-512-depth](Mountain-512-depth.json) · [frames](Mountain-512-depth.csv) | 452,500 | 51 | 33,172 | 82.500% | 100% | 0 |
| [Mountain-512-fixed](Mountain-512-fixed.json) · [frames](Mountain-512-fixed.csv) | 396,289 | 0 | 0 | 100.000% | 100% | 0 |
| [MountainCaves-256-fixed](MountainCaves-256-fixed.json) · [frames](MountainCaves-256-fixed.csv) | 416,818 | 1 | 207,154 | 100.000% | 100% | 0 |
| [MountainCaves-256-normal](MountainCaves-256-normal.json) · [frames](MountainCaves-256-normal.csv) | 847,407 | 376,976 | 637,743 | 82.419% | 100% | 112,449 |
| [MountainCaves-512-depth-P14b](MountainCaves-512-depth-P14b.json) · [frames](MountainCaves-512-depth-P14b.csv) | 470,749 | 0 | 51,421 | 82.419% | 100% | 0 |
| [MountainCaves-512-depth](MountainCaves-512-depth.json) · [frames](MountainCaves-512-depth.csv) | 466,497 | 0 | 47,169 | 82.419% | 100% | 0 |
| [MountainCaves-512-fixed](MountainCaves-512-fixed.json) · [frames](MountainCaves-512-fixed.csv) | 416,814 | 0 | 0 | 100.000% | 100% | 0 |

## What remains after replacement

Earlier fallback geometry and native Vista roots are distinct. Here the cohort is **direct publications requested by a strictly coarser ancestor** in the accepted feedback. The last column counts surviving publications that never appeared in a subsequent gather free of the ancestor bit, including the publication frame. This measures persistence after the ancestor disappeared, without assuming these pages were useless. Keys may also support fallback or filtering. A smaller idle count can reflect eviction under pressure.

| Run | Last ancestor frame | Direct ancestor publications | Still resident at 224 | No later ancestor-free request |
|---|---:|---:|---:|---:|
| Mountain-256-fixed | 126 | 346,017 | 154,671 | 35,699 |
| Mountain-256-normal | 126 | 418,780 | 129,834 | 204 |
| Mountain-512-depth-P14b | 126 | 392,913 | 361,280 | 186,889 |
| Mountain-512-depth | 126 | 392,913 | 361,280 | 186,889 |
| Mountain-512-fixed | 126 | 345,518 | 345,518 | 220,846 |
| MountainCaves-256-fixed | 71 | 236,270 | 42,755 | 36,021 |
| MountainCaves-256-normal | 70 | 235,936 | 7,274 | 42 |
| MountainCaves-512-depth-P14b | 70 | 235,162 | 194,512 | 186,800 |
| MountainCaves-512-depth | 69 | 230,898 | 193,134 | 185,171 |
| MountainCaves-512-fixed | 70 | 240,364 | 240,364 | 227,301 |

Mountain P7a and P14b depth runs have identical per-frame audit counts. In MountainCaves the last ancestor frame is 69 for P7a and 70 for P14b. Their earlier geometry histories differ slightly. Neither shows repeat generation at 512 MiB, and both reach the same settled phase overlap. These separate launches cannot attribute the initial one-frame difference to shader choice.

No measured gather carried a surviving back-face bit. For depth arbitration compare the [independent pixel evidence](../pixel-results/README.md). The key audit measures the screen winner's requests, so it cannot identify losing fragments. These diagnostic traces do not support throughput claims.
