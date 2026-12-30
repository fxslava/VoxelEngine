# Wave 15.1 excavation and signed placement

This investigation keeps the held S03 editor at ad8e8f2d. The S06 integration uses the same source scene and vegetation library. All GPU jobs ran serially on the home RTX 5070. The camera, three dabs, section, shading and mesh settings are pinned in each run receipt. No geometry scheduling change was made. The Wave 14 refresh and sculpt grants remain 8 each. P14b uses 600 µs, policy 2 for material streaming, 20 octaves and 8× tiling.

## Which clock measured 175.609 ms?

The original log timed the worker executing the terrain action. It did not have child spans. The original input frame 70 lasted **40.088 ms** including 35.312 ms in Present, 0.722 ms in editor actions and a separate GPU scene of 5.972 ms. A second, distinct stall was synchronous screenshot export at zero-based frame 84 (automatic frame-85.png export). The CPU frame took **500.067 ms**, of which 498.53 ms separated submission and Present. The GPU scene took 5.673 ms. The renderer flushes, maps and encodes PNG before Present. The unmodified replay gave 184.747 ms on the worker, 8.205 ms on input frame 70, and 527.190 ms at the same screenshot. The captured route includes undo, redo and multiple exports. It is retained separately from clean frame-rate measurements.

With the final engine and the same capture actions the worker took 60.836 ms. Frame 70 took 6.452 ms CPU and 6.349 ms GPU. Frame 84 still took 583.316 ms CPU and 6.434 ms GPU, with a 576.687 ms gap before Present. Screenshot capture remains synchronous.

The fully instrumented replay with the same capture actions and original lazy initialization measured **186.755 ms**. These are additive elapsed times from that replay. They cannot reconstruct unrecorded timings in the original run.

| Worker stage | ms |
|---|---:|
| Journal begin | 0.103 |
| Voxel stage including the ancestor filter | 139.880 |
| Commit including 46.647 ms of durable flush and 0.003 ms of publication | 46.743 |
| Other dispatch and bookkeeping | 0.029 |
| Total | 186.755 |

Within voxel staging, sampler creation cost 9.857 ms and the sample calls cost 11.867 ms. Brush dispatch took 114.120 ms, including 95.808 ms of runtime shader compilation, 11.583 ms of queue/resources and 1.121 ms of PSO creation. Sample and brush CPU fence spans summed to 6.913 and 3.528 ms. Their GPU kernel-plus-copy spans were 5.760 and 3.067 ms. Brush upload took 0.628 ms. Sampler and brush CPU readback spans were 0.140 and 0.012 ms. Voxel allocation took 0.301 ms, puts took 1.211 ms. Ancestor filtering overlaps the sample and journal totals. Do not add the nested counts to the table.

One fine page and ten ancestors were edited. The sampler records GPU work and consumes results on its worker. This path has synchronous worker readbacks, repeated composed-density evaluations and per-revision scratch. The vegetation pass separately evaluates L0 from the same authoritative source including the positive halo. It does not CPU-sample the volume or read density back. A draw page and an independently resident vegetation page have different lifetime, identity and coverage. Blind reuse would expose holes or stale material. This change removes redundant neighbor refreshes without sharing draw allocations.

## Interactive editing

Interactive input waits for an authoritative preview at TerrainPanel::awaitFramePreview. The first instrumented drag spent 117.256 ms waiting in a 123.204 ms CPU frame. Brush compilation took 89.029 ms, queue and buffer creation 9.901 ms and PSO creation 4.592 ms. Earlier releases and vegetation-off controls show the same cold path. FXC now compiles the same two SM5.1 kernels during the native build and embeds them in the binary. The voxel PSO, brush resources and world sampler queue initialize before input. Builds without the Windows SDK FXC tool retain a runtime fallback. The input contract and durable commit are unchanged. A slow worker can still extend a preview frame. No vegetation wait was added.

Nsight Systems measured 232.121 ms before and 102.246 ms after warm initialization on the instrumented single case. Both captures are excluded from frame statistics. Time between the first and last worker submissions fell from 147.250 to 44.940 ms. Post-fix there were still 17 submissions and 51 maps, with six committed allocations and no worker queue or compute PSO creation. The worker track showed 17 submissions, 11 resource copies, 6 buffer copies, 9 committed-resource creations and one compute PSO. Native calibrated timestamps distinguish queue execution from wall spans. Two pre-fix device removals reported 0x887A0006 with no fault address. One was at frame 48 before the drag. The other occurred at frame 70 during sampler initialization before its first submission. Graphics breadcrumbs stopped at different operations. Eager creation removes that initialization overlap. The records do not establish the cause of device removal.

## BrushFirst vegetation

At 15.625 m per L0 page and 0.24 m spacing the planner divides each page into 4³ candidate cubes. A single edited owner changed the stamps of eight consumers because of the positive halo. Dropping all eight sets of empty bits reopened 512 positions including **415 already empty**. The 1024-slot set evicted 512 entries and issued 256 + 256 grants. Delayed negative feedback then retired 203 + 212 empty candidates and repopulated 415 displaced slots. That is 927 grants across four frames, 237,312 lanes. Near draw count fell from 1409 to 224.

The store supplies changed sample extents for a single consecutive voxel publication. Unknown, skipped or racing revisions use conservative dependencies. Backing-only commits preserve stamps. Quantized no-ops preserve geometry support without invalidating roots. A local CSG update uses each bounded affected operand, including old and new extents, rather than the area between unrelated objects. Large or unknown change sets fall back to whole affected pages. Root invalidation includes a two-sample halo. Unaffected negative rows, instances and blade allocations survive. Dirty slots get a new identity and reject prior GPU feedback. An unavailable source suppresses only affected cubes. A held LOD reservation never makes stale vertices drawable.

**ISOLITH_GRASS_BRUSH_CUBES** defaults to 32 per frame. It limits brush recovery, including new-page demand and delayed feedback. Geometric distance to the brush orders grants inside the selected working set. The general cap **ISOLITH_GRASS_CUBES_PER_FRAME** defaults to 256 and the independent **ISOLITH_GRASS_PAGES_PER_FRAME** staging cap to 12. These counts bound work but cannot guarantee its duration. Page preparation uses nonblocking input staging. CPU planning and GPU generation still consume frame time. Graphics commands follow terrain, with no vegetation-specific drain or blocking GPU readback.

A separate 1,650-frame stress run (final-151-on-drag-tiny-long-light) limited brush generation to two cubes. Every active frame issued exactly two grants, with no frame above two from press through undo, redo and recovery. The minimum near draw count during the stroke was 834. The backlog peaked at 753 across history actions, with the last grant at frame 966. Frames 1632–1647 agreed with the default run at 400–415 on placement counts, the sampled anchor fingerprints and all blade and model draw counts. Visibility and refinement diagnostics differed. A cap this low delays recovery. The default remains 32.

## Surface diagnosis

The ceiling really showed grass. The isolated procedural draw still showed it when all mesh layers were disabled. A color probe located those roots above world Y 24. Near X −103 and Z 52 the composed bytes rose from 95 at Y 22.75 to 158 at Y 23.24 and fell again from 165 at Y 24.71 to 102 at Y 25.20. These are the ceiling and upper passage floor. Of 61 downward roots in the ceiling probe box, zero admitted blades. The magenta diagnostic marks fragments that passed the old reciprocal-position test even though interpolated clip W exceeded the terrain depth. Explicit perspective interpolation of clip W and one shared HiZ level-zero comparison now hide upper-floor assets behind rock.

The native solid test is density above 127. The derivative of the trilinear interpolant at each crossing, negated and normalized, points toward air. XZY storage, each sweep permutation and the iso level match the mesher. Axis magnitudes only resolve duplicate sweep ownership. Both paths consume the same outward normal and test the signed dot product with world up against cos(maxSlope) through cos(minSlope), plus the elevation interval. The distribution mask and asset tilt are separate. No upward flip is applied. Alignment zero can leave a downward-eligible asset upright without admitting it to a floor.

The authored ShortGrass range of 55–125° also allowed genuine wall and overhang anchors. S06 demonstration presets use 0–55° for that mesh and retain 0–52° for procedural grass. A moss-like wall layer can use 60–120° and the calcite stalactites use 126–180°. No species name is hardwired into the shader. Timed trials retain the original scene. The normal view selects the full 0–180° interval at unit weight and hides meshes. Green tips indicate up, amber indicates the wall band, pink indicates down.

## Results on the RTX 5070

The original 15.1 scene and final release at 34c14a4e were compared with identical scene bytes. All times below are milliseconds. The offline index adds the three earlier-release controls, disabled distribution, individual receipts and links to full timelines. The unchanged controls and the disabled case were repeated in the second batch. The final brush caps and CSG bounds apply only to voxel distribution.

| Quantity | Held single | Final single | Held drag | Final drag |
|---|---:|---:|---:|---:|
| CPU frame P95 | 6.900 | 6.984 | 11.147 | 7.936 |
| CPU frame P99 | 7.464 | 7.226 | 13.408 | 10.130 |
| CPU frame worst | 8.704 | 7.264 | 129.986 | 19.976 |
| Graphics P95 | 6.745 | 6.509 | 7.507 | 7.365 |
| Graphics P99 | 7.340 | 7.109 | 7.848 | 7.570 |
| Graphics worst | 7.349 | 7.133 | 8.030 | 7.636 |
| Maximum interval between Present returns | 8.712 | 7.256 | 129.983 | 19.980 |
| Geometry refreshes through recovery window | 32 | 32 | 875 | 875 |
| Recomputed vegetation density pages during input window | 8 | 2 | 1187 | 179 |
| Regenerated cubes during input window | 927 | 28 | 28004 | 1184 |
| Minimum near grass draw count | 224 | 757 | 224 | 1401 |

The clean single action took **171.032 → 64.642 ms** on the worker. Final staging consumed 24.227 ms, commit 40.285 ms including a 40.188 ms durable flush. First changed center terrain took **184.959 → 76.649 ms**. Vegetation settled at **218.349 → 104.364 ms**. The terrain, material and vegetation backlog drained at **239.365 → 131.809 ms**. Lighting first reported zero pending at frame 209 before and 179 after, about 880 and 708 ms after input, respectively. The material generator still produced 16 pages at the end of each observation. Neither run had uncovered terrain or material pixels. The edit did not rewrite the material stack. Peak pending material pages were 9584 and 8153.

Final vegetation GPU maxima were 0.010 ms for density preparation, 0.030 for placement, 0.504 for blade geometry and 1.355 for the complete pass. CPU maxima were 0.274 for page preparation, 0.269 for ranking, 0.017 for pool planning and 0.105 for recording the density commands. Maxima span different frames. The independent terrain compute queue recorded 5.406 ms of density evaluation, 0.160 of classification and 0.156 of emission summed over incoming batches. Native graphics-ring waits peaked at 5.100 ms. These queues overlap.

A separate draw-decision capture verified L0 page (56,5,65), physical slot 237 and revision 2. Before the fix it published at 192.710 ms and drew in GPU tick 100, renderer frame 99, with terrain G-buffer completion at 197.601 ms. After warm initialization the corresponding proof run published at 83.859 ms and drew on GPU tick 84, frame 83, with G-buffer completion at 88.799 ms. Readback notifications arrived later. These proof runs use additional instrumentation.

The final cut issued 6, 12, 3 and 7 grants at frames 80–83. Frame 80 waited on source availability by suppressing five affected near slots. Near draws went from 1409 to 757 for that one frame, then reached 1436 when the two pages arrived. This bounded hole is visible in the count plot. A repeat where inputs were ready immediately took 18 and 10 grants without the dip. Time to first visible terrain and time to complete restoration should be evaluated separately.

The drag produced 105 previews in both cases. Preview publication P95/P99/max fell from **6.234 / 6.630 / 123.973** to **2.718 / 6.013 / 15.593 ms**. The first frame still waited 14.360 ms for the brush. Input-to-first-terrain was 19.793 ms. Vegetation settled on frame 182. The other edit queues drained **47.338 → 41.306 ms** after release. Lighting remained pending before the next history action. Measurements of a complete idle background would be misleading.

Collision was inactive in the original camera route. The separate nested-contact run went from 100 generated pages before editing to 115, with 15 replacements. Pending pages fell from 11 at the frame 80 log sample to zero at 100. The log reported a 0.0005 ms peak lock and 3.609 ms peak worker fence through that sample. This covers camera collision only. There was no active Play body.

## Occupancy checks

| Test | Probe roots before → after | Incremental cubes | Cold cubes |
|---|---:|---:|---:|
| Add voxel island | 0 → 377 | 18 | 3850 |
| Erase voxel island | 377 → 0 | 24 | 3868 |
| Excavate original ridge | Outside island probe | 28 | 3868 |
| Add CSG sphere | 0 → 454 | 77 | 3843 |

Both transitions matched a cold rebuild. The erase also returned the pre-add placement fingerprints. CSG published two region records and both were honored. An early implementation discarded both whole pages, regenerating 230 cubes. The final union of local supports reduced this to 77. After additive sculpting the active roots matched, while the warm scan retained 12 more empty entries outside the selected set than the cold scan.

## Manual review and release verification

S03 stays at the original checkpoint. In S06 use LaunchSculpt.cmd for the editable scene and LaunchExcavate.cmd for the original scripted cut, undo and redo. LaunchFloor.cmd, LaunchWall.cmd and LaunchCeiling.cmd start on the three comparison cameras. LaunchNormals.cmd shows signed surface classes. LaunchStalactites.cmd selects the calcite library. Each run writes a private scene, journal and preferences under a fresh manual directory. Keep S03 mounted for the immutable source scene, layer bindings and distribution library. The initial camera uses the same pose as the captures. Interactive viewport size and temporal history can change the image.

A separate startup error appeared only without grass CSV tracing. Both Generate variants compiled with FXC. The counter-free DX12 variant returned 0x8007000E on this workstation before grass pool allocation. That code alone cannot establish a VRAM shortage. The normal and instrumented paths now use the same blade-generation counters. Both compile to the measured shader bytecode (SHA-256 1c7348e03cc803a9d5efa52808d44a2bf25f29b778db5ec8524622a0ec27721d). The normal path does not open a trace file. The Release change in 3df84463 adds operation names to DX12 errors and a regression test for shader parity. This issue is separate from 0x887A0006.

All seven S06 launchers reached their frame limits and exited successfully with tracing off. The excavation launcher completed cut, undo and redo. The 525-test native suite passed on the timed engine. The volume planner, fields, asset round trips, eight surface tests and FXC checks passed again with the release shader fix.

For a separate cross-check at 3df84463, release-151-on-single-retail and release-151-on-drag-retail disabled grass CSV output and layer profiling while retaining native frame timestamps and identical timing windows. CPU P95 / P99 / maximum were 6.880 / 7.276 / 7.427 ms for the cut and 9.425 / 10.497 / 19.701 ms for the drag. GPU graphics maxima were 7.124 and 7.383 ms. The cut took 76.749 ms on the worker and changed center terrain in 95.607 ms. These extra runs do not report vegetation queue recovery. The detailed comparisons above keep tracing enabled on both sides.

## Reproduction and boundaries

Use the workspace resolver, Mountain migration and Release build in an isolated follow-up checkout. Run tools/w151_check.ps1 under the build lock. Under the adapter benchmark lock, run tools/w151_stall.py with fresh case names. The pre phase uses held S03, 142 uses the legacy worker and 15 uses S03's control. Any non-pre 151 run uses this integration. Set W151_SOURCE to the original slot and W151_NSYS to the nsys executable when needed. The script refuses existing case paths. Receipts identify binaries and input scenes. The original action file is checked against its S03 digest. Wave 15 rejects four slope ranges above 90°, so those private controls cap their endpoints at 90°. This does not change the brush, geometry, camera or heightfield.

- Compare pre-151-on-single-r1, pre-151-on-drag-r2, final-151-on-single-r3 and final-151-on-drag-r3 with 142-off, 15-off, 15-on and 151-off. Use the suffixes tiny, proof, contact, nsys or settled for separate diagnostics.
- For all four final-151-on-cache cases use add, erase, cut and csg. Run tools/w151_cache_parity.py after completion. At frame 300 clear density residency and the root planner, keep terrain and camera fixed, and compare 16 same-phase frames after settling. Count, XOR of IDs and positions, summed normal and admission fingerprints, mesh-rule fingerprints, LOD draw counts and triangle counts must match. These order-independent fingerprints can miss collisions. A cold scan can retain a different number of proven-empty cells outside the active set.
- Use tools/w151_stall_stats.py ../reports, tools/w151_stall_graph.py ../reports and tools/w151_orientation.py to regenerate the evidence. The two one-off probe images are retained as original captures. Run tools/w151_stall_report.py last to build index.html. Use tools/w151_review.ps1 -Prepare to regenerate local launchers. A launcher takes its own adapter lock. Do not nest it inside a benchmark action.

Statistics use zero-based frames 70–259 for a single edit and 70–179 for a held stroke. Delayed presses start at 150. The drag exercises cut, inversion, misses, release and later undo/redo. CPU frame wall time includes waits. The GPU column is the graphics span. Compute may overlap it. Neither Present return nor G-buffer completion measures physical scanout. First visible terrain is the first of two consecutive center-depth changes above 1 cm against the same temporal phase. Vegetation catch-up requires no pending generation and stable counts within 1% or two draws against the settled phase. Queue recovery includes incoming geometry, dirty and uncovered terrain, pending material work and vegetation. Lighting is sampled every 30 frames. Continuous temporal work prevents a claim of complete global idle.
