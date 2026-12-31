# Full Mountain in S10

The Native DX12 Release checkout is on feature/material-graph-w17-01a2cc31. The integrated base is 6655838487735d352f47be6deeffffb2d9453b8f. The pre-extension comparison is retained at 056eb31b416793b40143b340e2d589d70fc89bdc on feature/material-graph-w17-01a2cc31-36m. Launch one scene at a time from the held slot.

| Launcher | Scene |
| --- | --- |
| LaunchMountain.cmd | Standard Mountain, ground camera, with the [LOD-adjusted graph](w17-ground-detail.md) when the private full-terrain assets are present |
| LaunchFullMountain.cmd | Independently saved FullMountain.scene, original calibrated three-scale response, aerial start. This is the flight reference. |
| LaunchCalibratedMountain.cmd | Previous 36 m radius control using SpatialMountain.isograph |

## What is reconstructed

The original 8193 × 8193 Mountain height and RGB16 images cover XZ from −1000 to +1000 m on each axis. The [builder](../tools/w17_full_source.py) checks registration against the original color and vegetation fields. It processes strips, filters source colors in linear light and uses vegetation suitability as a classification input. Spatial weights are derived from the source. The original color replacement is disabled. A categorical map stores two preset IDs and a normalized mass per cell. The shader filters weights by ID before selecting two finishes, then uses three-scale triplanar sampling and height priority. The source image never supplies visible pigment to the reconstruction. The eight [calibrated Megascans presets](w17-mountain-substrates.md) remain private to S10.

| Family | Share of measured surface area |
| --- | ---: |
| Light exposed rock | 1.07% |
| Dark rock | 17.39% |
| Sandstone | 7.25% |
| Weathered gray | 1.03% |
| Red rock | 5.71% |
| Dry soil | 45.70% |
| Scree | 6.59% |
| Mossy soil | 15.27% |

Weights are area-weighted source masses before the GPU height blend, tint and vegetation. They sum to 1 within 1.2e−11 before rounding. The plan area is **4.000 km²** and the triangulated reference exterior is **4.270690 km²**. The CPU coverage check measured 100% opacity on 16,785,409 reference vertices and 16,777,216 cell centers, including edges. The CPU simulation of the sparse GPU proxy passed the same checks. These tests measure the authored exterior. They do not measure opacity at every possible raster sample, interpolated mesh LOD or edited surface.

## Fields and residency

Mountain primary and Mountain secondary use complementary coverage on one world-anchored 4097² grid at 0.48828125 m. The pair shares 16,641 padded 32² tiles. Each sample packs original height and weight. A coating extends 1.3 m above and below that original height with a one-texel feather. A local edit materializes only touched 4³ bricks at 0.1220703125 m pitch. Explicit erasures override the implicit base. Terrain edits leave the original band in place. The primary and secondary masks bias the spatially chosen pair. They are not eight independently painted species maps. Distribution and vegetation tint fields remain separate.

The GPU samples a 513² fine window and a 1025² coarse grid. A 0.5 m height error bound retains fine data in 9,296 of 1,048,576 possible relief correction leaves. Window movements invalidate entering strips. Distant sheets require compatible, unedited coverage and a pitch of at least 0.22 m. The receiver filters original height before applying the vertical band and retains a geological fallback. Its allowance for coarse terrain error grows by up to 6 m at the coarsest LODs. This can soften shallow cuts at long range. Fine sampling preserves physical thickness. Incompatible masks or explicit volumetric overrides fall back to 3D evaluation.

| Storage boundary | Bytes |
| --- | ---: |
| CPU shared tile payload counted once | 68,161,536 |
| CPU packed surface snapshot | 10,444,888 |
| GPU-visible mask payload per ring | 10,444,888 |
| Two fenced upload rings combined | 20,889,776 |
| Persistent fields.vvf including pre-existing fields | 120,721,264 |
| Increase over original VVF | 68,161,976 |
| Separate seed FullMountain.bin | 67,141,636 |
| Separate family data texture on disk | 32,807,508 |

Byte counts exclude allocator padding, object headers and process-wide caches. GPU-visible upload buffers use shared memory. The categorical data texture remains resident separately from the streamed mask, about 85.3 MiB including mips. The PBR library uses about 128 MiB. The physical cache still reserves 419,328 slots, including 216,373,248 bytes of coating storage after activation. Splitting geological and coating allocation is deferred. It needs separate eviction, fallback ownership and recovery after edits.

## Verification

Run tools/isolith_dev.py under the slot build lock to resolve immutable inputs. Prepare [private calibration](w17-mountain-substrates.md) and run python -B tools/w17_full_source.py --output ../full before resolving again. Deployment seeds missing assets only. Keep a fresh slot for regeneration to avoid replacing edited graphs. GPU scripts below require the owning slot's benchmark lock.

- tools/w17_snapshot.py creates the private FullMountain.scene if absent. A fresh editor loaded its VVF3 archive without a fixture, inspected a mask, painted, undid, redid, excavated, undid and redid again. The saved document hash stayed unchanged.
- tools/w17_flight.py produces the three aerials, the 180-frame H.264 descent and a separate capture-free profile. The reference uses the authored Mountain color layer in Replace mode with extended reach. All three views use the same camera, environment and exposure. The movie is a fixed replay with two ticks per pose. Its 30 fps encode rate is independent of measured GPU performance.
- The RTX 5070 flight at 1440 × 810 measured median/p95 GPU frame times of 5.50/7.34 ms, material residency 1.11/1.46 ms and deferred composition 2.72/3.65 ms. The timing run published 774,676 pages in 360 material frames. Combined camera and edit Bake took 91.81 ms, or 0.119 µs per generated mixed page. Shared Detail took another 15.95 ms. Seven fine-window movements followed initial upload. The pending queue peaked at 148,952 and drained to zero with no reported feedback overflow.
- The separate instrumented flight generated 819,975 pages, 803,491 with coating work, and skipped geology on 362,620 (44.22%). Counts overlap. The initial aerial skipped zero of 208,983 warm-up pages because coarse receivers retain geological fallback. The [XZ study](w17-xz.md) isolates eligibility cost and sparse lane utilization. [Page timing boundaries](w17-bake-timing.md) explain why the mixed-page number cannot benchmark a standalone generator.
- tools/w17_collection_check.py exercises World Outliner, Terrain Layers, Sculpt Layers, Voxel Fields and Asset Manager using a private layout. Eight field rows in a 158 px dock had a 93 px body with a 118 px scroll range. At 652 px the 587 px body fit every row without scrolling. Floating sizes 208 × 160 and 672 × 774 produced scroll ranges of 143 and 0 px. Linked selection, pointer selection, scroll and explicit reveal passed with no parent scroll. The scene had 18 terrain rows, 149 assets, one sculpt row and an empty World Outliner. Tests used the current display scale. No multi-monitor DPI change was simulated.
