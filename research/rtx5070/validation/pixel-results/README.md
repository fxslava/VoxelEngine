# What changed at the stationary camera?

**The settled switches followed the 16-frame sample cycle.** In frames 193–224 the normal Mountain camera recorded 1,264 adjacent Vista ↔ detail winner changes. MountainCaves recorded 1,232. The counts fell to zero when comparing equal phases, including bitwise nearest D32 depth comparisons. A separate run pinned to one Halton phase also recorded zero adjacent switches. The conclusion applies to this pose and observation window.

[Frame totals](summary.csv) count pixel observations, including repeats across frames. The last32 temporal columns compare the listed frames to their actual predecessors, including predecessors before frame 193. All ten runs covered frames 1–224 at 1280 × 720, 1 texel/pixel, 8× and 4,096 pages per frame. [Acquisition and definitions](../pixels.md) describe the source marker, diagnostic controls and depth instrumentation. Blank depth fields mean the depth side buffer was disabled.

## Competing geometry

| 512 MiB P7a | Mountain | MountainCaves |
|---|---:|---:|
| Visible terrain observations | 204,611,438 | 195,064,212 |
| Both classes reached pixel shader | 1,158,065 | 8,543,025 |
| Vista won on those rays | 1,153,316 | 8,534,501 |
| Detail won on those rays | 4,749 | 8,524 |
| Equal D32 values | 0 | 0 |
| Gap ≤4 ULP | 0 | 8 |
| Gap ≤16 ULP | 0 | 17 |
| Smallest gap, all frames | 206 ULP | 1 ULP |
| Smallest gap, final 32 frames | 481 ULP | 477 ULP |

On MountainCaves the eight closest P7a samples were all on scanline 35 near the upper left corner. Frame 61 had x = 2, 8, 9, 10. Frame 68 had x = 2, 3, 4, 16. Seven changed from root LOD1 to detail LOD0 on that frame and the eighth changed on frame 69. Each was detail LOD0 sixteen frames later. This localized startup transition warrants attention when inspecting seams. The observations do not establish persistent depth fighting. Overlap also includes geometry occluded across real depth discontinuities.

Across the ten captures no surviving terrain pixel had back-facing raster winding. Culling is already active on the normal solid camera draw. This observation says nothing about hidden triangles or the sign of a shading normal. The tested view gives no basis for removing Vista coverage or applying extra culling in caves.

## Exact material coverage by geometry source

The percentages below include startup, calculated independently within each winning source over all 224 frames of each P7a 512 MiB depth capture. A geometry ancestor is a different classification from a fallback material sample.

| Winning geometry | Mountain observations | Exact | MountainCaves observations | Exact |
|---|---:|---:|---:|---:|
| Coarser Vista ancestor | 92,353,280 | 49.85% | 44,786,620 | 21.44% |
| Native Vista root | 112,124,569 | 98.99% | 150,056,253 | 84.43% |
| Refined detail | 133,589 | 99.62% | 221,339 | 99.23% |

No ancestor pixels remained in the final 32 frames. Native Vista won about 99.85% of terrain pixels at this view. The 512 MiB runs were fully exact then. At 256 MiB with normal jitter, Mountain recorded 102,143 fallback observations and MountainCaves 100,830. With fixed jitter both counts fell to zero. A fixed sample changes demand and serves only as a control.

P7a and P14b matched all owner/LOD and nearest-depth digests on Mountain and 218 of 224 on MountainCaves. Their final 32 rows matched in both scenes. The separate 256 MiB P7a owner-only captures matched 224 and 214 owner/LOD digests against the corresponding 512 MiB depth runs. Startup schedules differ, so use the phase-aligned stable interval for attribution. Coverage counters agreed with the independent material CSV on every frame. This does not establish bitwise equality of the rendered colors.

[Mountain early](Mountain-8.png) · [Mountain settled](Mountain-224.png) · [MountainCaves early](MountainCaves-8.png) · [MountainCaves settled](MountainCaves-224.png). Blue shows native Vista, violet coarser Vista, green detail and amber cross-class overlap. Red marks gaps of at most four ULP. The overlap overlay takes priority over the winner color.

Run `python -B measure.py PATH_TO_OWNERSHIP` on completed captures to regenerate the gzipped frame tables and summary. The per-frame columns include source-conditioned exact, fallback and uncovered counts, temporal changes and two digests. Source masks are checked against coverage and D32 availability before aggregation.
