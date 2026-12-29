# Wave 11.2 qualification on Intel UHD Graphics 630

**GO for local manual evaluation. Hold general release and promotion.** The functional checks support review on this workstation. Cave frame times and physical pointer feel need user acceptance. The workloads do not establish sustained 30 or 60 FPS.

## Evidence and scope

Native DX12 Release with CUDA disabled. All editor runs used the workstation adapter lease. The baseline was the archived Wave 11.1 executable validated at 78a2391, checked against its original sweep SHA-256. The handoff at b37d199 added documentation. The full rendering, section, input, history, native and paired measurements below used the integrated e337f8d tree. Later changes added packaging, window migration and preference fixes. The editor was rebuilt and the workspace, persistence, grass and field checks repeated on the updated executable. The renderer and section gizmo mechanics stayed unchanged after those measurements.

| Area | Observed result |
|---|---|
| CPU and DX12 | 507 native tests across 68 suites passed. Includes separate sculpt targets, locked, hidden and removed layers, duplicate transactions and clipped picks. CPU cap reference passed 73,728 corner reads and 24,576 parity cases. Debug-layer mesh suite passed 256 cases, capacity, seams, recovery and stride checks. |
| Editor | 1280 × 720 toolbar replay completed nine family changes, including six rapid changes. Both closed palettes restored to dock 7. Viewport focus, field ID 1 and revision 326 held. Section enabled during sculpt. Canyon shortcut replay completed seven checks, canceled a live gesture with ten previews and committed no edit. Height and voxel replays each committed after 110 continuous preview frames. |
| Layout | Fresh start and seeded floating, redocked and legacy layouts passed after correcting the migration trigger. Both brush banks, preset choices, panel visibility and toolbar labels survived restart. Upgrading put both brushes in dock 7 and Voxel Fields in dock 3. |
| Section | Frontal and oblique queued drags, cross-handle strokes, camera flight and recentering passed. Field revision increased from 326 to 336 for each. The two moving sweeps and seven additional streaming traces reported zero invalid IDs. |
| Box | Six captured face drags per scene passed. Other five coordinates stayed fixed per drag. Inversion and camera turns preserved bounds and field revision. Mountain included a detached sphere, enclosed void, 14 m volume path with radius 3.5 m, undo and a simultaneous X cut. MountainCaves crossed a page boundary in 31 steps. Both routes moved through and around the bounds. |
| Coverage | All 190 inside and 22 outside Mountain frames, and 97 inside and 25 outside cave frames, had caps and no uncovered demand. Both recovered on the first frame after disable. Cave startup showed 182 and 38 uncovered requests on ticks 1 and 2, before isolation. The separate saved-scene reopen warmed up over ticks 1–3. No later gaps occurred in these traces. |
| Grass and fields | The grass-enabled 278-frame box replay had no invalid IDs or uncovered demand. The tint edit refreshed 1,692 entries without rebuilding geometry at frame 56. Density invalidated nine of 1,024 regions at frame 102. Draw count changed from 1,500 to 1,065 and returned to 1,500 on undo. The raw field slice matched byte for byte after redo, cache restoration and a separate save and reopen. The format script exercised R8, R16, RGBA8, BC1, BC4, BC5 and BC7. |
| Storage | Saved formations matched 1,056 pages and mineral weight matched 895. Undo took the formation atlas from 1,056 to 895 pages, redo restored it. The 128-page pressure case reached 256 evictions before returning to 895 resident and zero pending. Field codec, RAM pressure, migration and disk checks passed. |

## CPU and GPU comparison

Times in ms, median / P95. The paired runs used the same mapped inputs and poses, no screenshot readbacks, VSync and grass off, 1280 × 720. Runs alternated which build went first. Moving windows cover frames 55–126 and fixed views cover 50–122. Frame is the main thread including waits. Vista and PageID CPU isolate CPU work. GPU frame uses queue timestamps.

| Route | GPU 11.1 | GPU 11.2 | Frame 11.1 | Frame 11.2 |
|---|---:|---:|---:|---:|
| Mountain sweep | 46.29 / 80.29 | 43.88 / 82.79 | 48.76 / 80.73 | 47.85 / 85.64 |
| MountainCaves sweep | 72.67 / 121.12 | 72.59 / 121.93 | 74.78 / 122.44 | 74.35 / 122.76 |
| Mountain unclipped | 99.91 / 102.34 | 100.84 / 102.63 | 100.70 / 104.31 | 101.59 / 104.44 |
| MountainCaves unclipped | 118.39 / 122.24 | 117.68 / 123.52 | 120.19 / 124.88 | 120.09 / 131.35 |

| Route | Vista 11.1 | Vista 11.2 | PageID CPU 11.1 | PageID CPU 11.2 |
|---|---:|---:|---:|---:|
| Mountain sweep | .186 / .296 | .199 / .362 | .026 / .047 | .024 / .075 |
| MountainCaves sweep | .214 / .797 | .238 / .822 | .027 / .059 | .026 / .062 |
| Mountain unclipped | .166 / .254 | .156 / .268 | .021 / .035 | .024 / .036 |
| MountainCaves unclipped | .283 / .419 | .298 / .491 | .025 / .038 | .026 / .040 |

The first 11.2 sweeps measured 44.68 and 73.55 ms against historical 40.27 and 69.43 ms. Rerunning the archived binary also increased both medians. The paired GPU differences span −2.40 to +0.93 ms for the medians. Mountain sweep GPU P95 increased 2.50 ms and main-thread P95 increased 4.91 ms. Matching feedback totals (777 and 2,014) and matching fills and evictions argue against runaway residency. Cave refreshes rose from 79 to 85. The inactive terrain path omits the box discard shader variant. The evidence does not establish a general slowdown or speedup from one pair per route.

The new box runs include scripted edits, camera changes and readbacks. Across frames 32–229 on Mountain and 32–139 on MountainCaves, GPU median / P95 was 50.77 / 104.05 and 67.00 / 108.33 ms. The cap pass took 1.10 / 1.85 and 0.85 / 2.50 ms. Main-thread P95 reached 500.11 and 341.03 ms in those capture runs. Use the uninterrupted sweeps for timing comparisons.

## Reproduction and limits

Use the verified development asset map and Mountain migration at the current revision. Build EditorApp, NativeVoxelTests and MeshGpuTests in a private Release directory. Run CPU tests outside device measurements. Run each editor or mesh check under the registered benchmark lock, using fresh output paths.

* tools/w112_layout.py exercises default, saved floating, redocked and legacy window settings in a private runtime. The test seeds saved positions and checks their actual reserialization. It does not simulate physical title-bar dragging.
* tools/w112_check_workspace.py checks the workspace input trace. tools/w112_box_input.py and tools/w112_isolation.py check the six faces and scripted inspection paths. Add --scene Mountain --grass for a grass-enabled run.
* tools/w111_run.py runs sweep and caves with --timings-only. Run frontal, oblique, stroke, reopen, eviction, normal and normalCave separately with captures. Use w111_metrics.py and w111_check_stream.py on those results. Compare the saved fields.vvf against the source grids with test_w11_fields.ps1.
* Run tools/w11_validate.ps1 for the field, grass, format and save suite. tools/w112_review.py reads the slot report tree, checks 17 streaming traces including both paired builds, and builds the offline gallery. Its optional --copy-to argument copies the review and linked images into a fresh staging directory.
* The slot reports contain both paired metric sets, executable digests, traces, logs and an offline comparison gallery. Pixel differences include temporal lighting. Exact saved values are checked separately.
* Physical pointer latency, tactile handle feel, custom multi-monitor arrangements and long-duration editing remain manual checks. Fine-grid picks may differ slightly from distant display LOD. Existing startup transients and cave frame times remain visible. No export or extraction is included.
