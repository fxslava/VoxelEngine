# ISOLITH Wave 4.1 — interactive virtual geometry

**Evaluation builds only. Release remains NO-GO.** The most visible improvement is live Heightfield and Voxel feedback during the drag. The biggest remaining risks are uneven response time, camera cuts, fine/coarse boundaries and DX12 quality under mesh pressure. See the release gates below.

The integration checkout is `E:/ISOLITH41/integration` on `wave4.1/integration`. Both packages use source `b6fcc18`. Later evidence and tooling changes do not change the executables. The work started at `wave4/integration` `744de84` with its existing stability history. Parallel work used isolated refresh, stroke, adaptive, migration, audit and validation worktrees. The [Wave 4 report](wave4.md), its raw evidence, the legacy assets, all prior references and the two local documentation changes in the original develop checkout remain in place. No develop merge or push.

The evidence root below is [artifacts/ISOLITH/Wave41](../artifacts/ISOLITH/Wave41). Start with [paired captures](../artifacts/ISOLITH/Wave41/bench/visuals.html), [trace summary](../artifacts/ISOLITH/Wave41/bench/summary.json), [paired controls](../artifacts/ISOLITH/Wave41/bench/paired.json) and [full test logs](../artifacts/ISOLITH/Wave41/release-tests). The ignored evidence is local. The versioned scripts reproduce it.

## Running the editors

Extract [Portable](../artifacts/ISOLITH/Wave41/release/ISOLITH-4.1-Portable.zip) or [DX12](../artifacts/ISOLITH/Wave41/release/ISOLITH-4.1-DX12.zip) to a writable folder and use `LaunchCanyon.cmd` for the editable example, `LaunchMountain.cmd` for the migrated scene or `LaunchEditor.cmd` for Foundry. Portable includes both backends. DX12 contains no CUDA executable or PTX. Both launchers use automatic selection and accept a forced backend. The checked archives contain only the manifest and its 79 or 58 files. Both packaged executables loaded Mountain to frame 300 on the RTX 5070. The archive checksums are adjacent to the ZIPs.

## Regional invalidation and delivery to the renderer

1. `TerrainStore::invalidateWorld` clips a finite, closed world AABB independently at L0 through L10. Sparse XZ columns carry Y intervals and monotone view revisions. Two sample widths on either side account for gradients and transitions. The index includes old and new vertical support, removals and filtered parents. A nonresident query sees its new revision without doing a read. No render handle exists on this path.
2. The authoring worker consumes at most four rays per batch and unions the changed samples from the interpolated dabs. The current stroke uses a single journal transaction. It flushes its tail and publishes a copy-on-write index after recomputing affected ancestors. A durable commit records the stroke once. Cancellation swaps the prebuilt rollback view at a fresh revision and retires outstanding reads before reusing offsets. A saved manifest still addresses a durable generation. Uncommitted previews are disposable. Manual recovery and the inherited journal growth limits still apply.
3. The camera forms the wanted set. A changed source rechecks occupancy and halo dependencies, including eight positive corner owners and CUDA's additional low face samples. The frame planner deduplicates logical keys before separating additions, evictions and refreshes. An outgoing page loses its refresh. The addition budget and camera admission are matched first. A dirty page outside the demanded set can remain dirty until demanded. Invalidation never heats or pins it.
4. DX12 stages up to eight retained uploads alongside ordinary fills. One lane may advance the most detailed already-queued page containing the latest dab. Other lanes preserve the waiting order, with coarser dependencies first at equal distance. This does not insert a request. Pending first uploads also use this queue. Existing mesh counting, prefix allocation, cross-LOD face caps and indirect dispatch operate on the new packet.
5. CUDA keeps the logical key and checks every contributing density binding during estimate and publication. Only camera admissions and a camera draw sweep can restore absent density. The retained refresh path evaluates and bakes into scratch. A replacement preflight counts surviving runs, credits shrinking and replaced runs, and leaves refused work drawable. Compaction may move vertices. The old mesh remains available while a replacement is pending. A gate orders the last source check and packet installation against index swaps. No additional device-wide synchronization is used for preview publication.
6. Limits include 8,192 input rays, 65,536 interpolated dabs, 1,048,576 indexed columns and 2,097,152 revision intervals. Failed updates abort the transaction. The 16 MiB terrain page cache is separate from index metadata, journal space, worker staging and render pools. Intermediate edits can increase journal and history size. These limits do not imply constant total process memory.

## Adaptive quality and temporal stability

Epic describes Nanite adjusting quality on streaming overcommit in its [UE 5.5 release notes](https://dev.epicgames.com/documentation/en-us/unreal-engine/unreal-engine-5-5-release-notes). The [Virtual Texture memory pool documentation](https://dev.epicgames.com/documentation/en-us/unreal-engine/virtual-texture-memory-pools-in-unreal-engine) describes residency-driven mip bias. Here the control applies to optional camera refinement. It cannot change the mandatory Vista bootstrap or enlarge a physical pool.

The projected error proxy is focal length in pixels times world sample pitch over distance to the block center, clamped in the near field. The target starts at 2.5 pixels times 2 raised to the bias. Above 80% load the bias rises at most 1/16 per observation. Blockage allows 1/4 steps up to 1.5. Recovery below 77% starts after 30 slack observations at 1/64 per observation. A hard mesh floor recovers more slowly after 90 low-load observations. The CUDA controller discounts an idle full density cache.

Refinement needs two observations within four ticks and error above 1.15 times target. A split can survive 24 missed observations and stays until error falls below 0.80 times target. Candidate families compete on estimated error reduction per occupied child with a retention bonus. The parent stays funded until the complete family is available. The CUDA governor ranks eligible victims using ancestor coverage, actual visibility age and projected loss per reclaimed vertex. It protects the last available backing run, including children anchored outside the parent's record. DX12 ranks eligible density leaves by temperature and substitutes covering ancestors at the mesh limit. Neither path uses authoring cache pressure as a camera signal.

An isolated 270-frame threshold jitter test produced 117 threshold-only transitions and 3 controlled transitions. Fine detail survived 140 frames overall and 5 of the 60 pressure frames. A discrete parent/child swap can still pop even with no eviction. Interpolating unrelated Marching Cubes vertex lists across topology changes risks folds and holes. The implementation uses family readiness and hysteresis. It does not implement continuous geometric morphing.

## Measured routes

Windows x64, MSVC Release, GeForce RTX 5070, driver 595.79. Both native CUDA and the separately configured CUDA-free DX12 Compute editor executed on that device. No second hardware vendor was available. All paired Canyon routes use a 960 by 540 viewport, the same saved input, camera, capture frames and budget within each backend. The baseline uses `744de84` plus event tracing in `c6e3f4e`. Fixed is an intermediate Wave 4.1 run with `ISOLITH_ADAPTIVE=0`. It includes refresh changes. Final uses the integrated controller. The CUDA travel and moving captures preceded the DX12-only focus hint. The CUDA refresh order and controller are the same.

Travel starts at (0,556,-48), moves +96 m on X at frame 135 and returns at 250, ending at 390. The scene requests 384 MiB. DX12 uses 384 MiB total, CUDA retains its existing two 384 MiB buffers. Short is the same stationary 55–68 drag through frame 300 with the original 1024 MiB DX12 and unchanged CUDA setting. Compare only within a backend. CUDA adds count installed nonempty meshes. DX12 counts coupled slot admissions. Reload means the same cascade key returned after eviction. LOD events compare selected overlapping ancestor and descendant keys in consecutive Present intervals. Each spatial count is in `bench/analysis/<case>/regions.csv`.

| Route | Mode | Adds | Evictions | Reloads | LOD events | Median L0 keys | Frame P50 / P95 / P99 ms |
|---|---|---:|---:|---:|---:|---:|---|
| CUDA travel | Wave 4 | 1252 | 413 | 218 | 2404 | 50 | 20.00 / 20.21 / 194.10 |
| CUDA travel | Fixed | 1131 | 296 | 108 | 2384 | 50 | 20.00 / 20.15 / 190.17 |
| CUDA travel | Final | 787 | 0 | 0 | 785 | 202 | 20.01 / 20.18 / 199.71 |
| DX12 travel | Wave 4 | 1368 | 910 | 343 | 1298 | 0 | 20.00 / 20.17 / 175.52 |
| DX12 travel | Fixed | 1348 | 890 | 343 | 1279 | 0 | 20.00 / 20.14 / 164.40 |
| DX12 travel | Final | 1344 | 886 | 332 | 1296 | 0 | 19.99 / 20.19 / 173.62 |
| CUDA short | Wave 4 | 1105 | 268 | 117 | 2255 | 53 | 20.00 / 20.11 / 201.31 |
| CUDA short | Final | 589 | 0 | 0 | 146 | 214 | 20.00 / 25.47 / 200.74 |
| DX12 short | Wave 4 | 1600 | 551 | 547 | 2048 | 294 | 19.98 / 40.01 / 252.71 |
| DX12 short | Final | 1061 | 8 | 8 | 1049 | 294 | 19.99 / 40.00 / 254.24 |

Travel reloads within 30 frames fell from 137 to zero on CUDA and 11 to zero on DX12. Bidirectional regions fell from 624 to 285 and 365 to 361 respectively. Previously selected CUDA L0 victims fell from 36 to zero. DX12 still evicted 371 previously selected keys, mostly L3 at the cuts. The remaining 332 DX12 reloads have median delay 110 frames. DX12 LOD transitions barely changed and were higher than the fixed run. This route does not demonstrate a general DX12 quality improvement.

The travel samples in `pressure.csv` separate four resource classes. CUDA reached 3196/6144 density slots, 5,557,869/5,704,253 governed vertices, 3,686,400 terrain RAM bytes and 38,065/2,097,152 transient cells. DX12 peaked at 720/1536 slots, 2,968,164/3,355,443 vertices, 2,637,824 terrain bytes and 316,316/16,777,216 staged bytes. These are sample maxima. Mesh cost dominated. DX12 reached a floor of L4 and ended at L3 with 679 reported visible replacements, zero rejected draws and zero overflow. CUDA reached a 4.575 px target. The pressure run did not exhaust the heightfield cache. Separate storage and private-producer fixtures exercise eviction and failure recovery.

## Live edits and responsiveness

Input time starts when the panel has a ray. A sample ends at the first Present return following a matching preview revision, submission, accepted packet and selected key containing the last dab or its ancestor. The selection can include an empty page or a DX12 GPU fallback. This measures a software latency proxy. OS input delay, actual rasterized pixels and scanout need separate instrumentation. Each stationary live replay holds the mouse from frame 55 to 165. Spacing yielded four actual dabs. The no-capture `profile` cases used isolated SSD recovery and 300 frames. Quantiles are nearest rank. With four observations P95 and P99 both equal the maximum.

| Profile | Before release | Preview refreshes / dabs | Center P50 / P95 / P99 ms | Frame P50 / P95 / P99 ms | Fence wait P95 / max ms |
|---|---:|---:|---|---|---|
| DX12 Heightfield | 4/4 | 375 / 4 | 59.88 / 119.67 / 119.67 | 20.00 / 20.18 / 40.04 | 19.75 / 59.45 |
| DX12 Voxel | 4/4 | 328 / 4 | 59.85 / 159.97 / 159.97 | 20.00 / 20.16 / 20.30 | 19.74 / 39.66 |
| CUDA Heightfield | 4/4 | 196 / 4 | 59.61 / 79.74 / 79.74 | 20.00 / 20.16 / 40.03 | 19.62 / 39.64 |
| CUDA Voxel | 4/4 | 114 / 4 | 79.73 / 99.63 / 99.63 | 20.00 / 20.13 / 39.95 | 19.65 / 39.54 |

| Stage medians in ms | DX height | DX voxel | CUDA height | CUDA voxel |
|---|---:|---:|---:|---:|
| Queue | 0.008 | 0.009 | 0.009 | 0.010 |
| Pick | 0.036 | 0.030 | 0.039 | 0.040 |
| Stage changed pages | 3.02 | 11.94 | 2.98 | 14.43 |
| Filter within staging | 2.13 | 9.40 | 2.22 | 11.77 |
| Dispatch wait within staging | 0.25 | 0.22 | 0.42 | 0.40 |
| Sample wait | 0 | 1.27 | 0 | 3.68 |
| Publish preview | 1.09 | 1.20 | 1.08 | 1.26 |
| Preview to center submit | 36.86 | 27.81 | 41.49 | 38.99 |
| Submit to acceptance | 0.50 | 0.54 | 9.46 | 9.23 |
| Acceptance to draw selection | 0.05 | 0.05 | 1.90 | 1.65 |
| Draw to Present return | 18.32 | 18.47 | 11.21 | 14.44 |
| Durable commit after drag, one sample | 122.70 | 495.71 | 530.19 | 683.10 |

CPU wait samples overlap other stages and include pacing. They cannot be summed as GPU execution time. Publication gate waits peaked at 1 µs in these four traces. The screenshots in the matched routes add large outliers. The pre-priority SSD runs matched only three of four DX12 center updates with medians of 379.78 and 359.61 ms. The earliest DX12 update in the new profiles used L1. The first matching L0 page anywhere in the dirty region took up to 420 and 500 ms. A fast ancestor does not guarantee immediate fine detail. The earlier `cu-after-voxel` trial reached 7.127 seconds to publish, including 4.645 seconds filtering, and 7.400 seconds to center Present during disk activity. This outlier remains unexplained. Faster isolated storage cannot guarantee its absence.

The 55–68 short drag matched one DX12 and three CUDA center revisions before release. Some revisions were superseded. Wave 4 deferred authoring until release and has no comparable incremental timing samples. With a 6 m camera move at the 384 MiB scene setting, Heightfield matched 10/10 DX12 and 10/11 CUDA revisions before release. P50/P95/P99 were 59.82/79.72/79.72 and 59.61/139.60/139.60 ms respectively. There were 615 DX12 and 422 CUDA preview submissions. DX12 evicted 454 slots while CUDA evicted none. These are separate camera and edit scenarios from the teleport test.

The capture controls use the raw 960 by 540 viewport. Frame 125 during the drag differs by more than four RGB codes in 10,144/10,267 center pixels for DX12 height/voxel and 10,265/10,290 for CUDA in a 160 by 160 square. Pre-press counts were 107/87 and 0/2. Streaming also changes pixels elsewhere, especially DX12 frame 85. See `visuals.json` for outside counts. The captures and matching revision events together show live feedback.

## Isolation, coverage and persistence

- Both 1,537-frame paired fixtures interleaved imports, projection, height, voxel and offline producers using synthetic visibility. CUDA recorded 3,230 grants, 2,974 evictions and 1,537 temperature updates. DX12 recorded 9,401 fills, 9,372 evictions and 1,537 temperature updates. All paired deltas were zero. Off-screen pressure, superseded estimates, full-pool shrink credit and last-ancestor protection passed. The four uncaptured profiles recorded 5,535 density binding checks including halo owners and pending retries. They had zero changed bindings, duplicate refreshes per Present interval or retained draw revision reversals.
- The first 300 stationary frames of each CUDA control and edit have identical unordered mesh and density admissions (589 and 2,588) and zero evictions. All frame timing differences in these events preceded input. DX12 had 208 event/key/frame differences before input in each comparison. Across the entire comparison the unordered multiset differed by eight adds and eight evictions for height and eleven adds and eight evictions for voxel. Asynchronous warmup and changed visible occupancy complicate attribution. The stronger graphical zero-difference gate remains open.
- During the CUDA voxel update, requests rose from 744 to 746. Two requests were uncovered at frames 57 and 58. All 558 previous draw keys remained, with no eviction. The CUDA travel cut exposed 63 uncovered requests tapering to one over 11 frames after convergence, with no mesh eviction. Fixed mode first reached zero at frame 82, adaptive at 39. Fixed had no later holes on this route. The baseline had only four CUDA coverage reports. The additional observations must not be interpreted as matched per-frame baseline regressions. DX12 travel reported no holes after frame 1. No observed retained draw loss was attributable to a refresh replacement. These counters cannot certify pixel coverage.
- All four cancellation runs saved the same durable file descriptors and checksums as the unedited input. After saving each completed stroke, the opposite backend reopened the snapshot, undid the entire stroke at revision 3 and redid it at revision 4. All four combinations passed. The native isolation suite also exercised denied writes, a torn commit, restart and large strokes. Unrelated existing disabled tests were left alone.

## Mountain conversion

`tools/migrate_mountain.ps1` checks the original 8,193 squared R32 source by SHA-256, normalizes its original range, and processes strips in increasing X and Z. Each legacy L0 center uses clamped taps at 2x−1 and 2x by 2z−1 and 2z. The 4,096 squared world-meter stream enters the Wave 4 importer with center placement and nearest sampling. The new scene uses one virtual height journal and no legacy entity. The original source and frozen layer are unchanged.

The independent reader compares the grid, manifest, every stored fine value and every filtered parent with the source-derived oracle. Both independent runs produced the same 91,586,912-byte journal with SHA-256 `6566f9fdba676e09c531f6d4e82576c263393940fad7783d0a52e35c8e95d965`. Both conversions returned 22,369,616 samples in 21,848 pages, split 16,384 / 4,096 / 1,024 / 256 / 64 / 16 / 4 / 1 / 1 / 1 / 1. Worst elevation error was 0.00002919 m. The center was 91.310577 m. Bounds are (−1000,−50,−1000) to (1000,250,1000), grid 128 by 20 by 128, pitch 2000/4096 m. See `repeat/verification.txt`. The rendering comparison uses camera (0,240,−800), pitch 0.35, pivot 840. The dedicated legacy path returned a 3440 by 1440 framebuffer for the requested 960 by 540 projection. Normalizing skyline positions to the requested dimensions gave peak X 678 in all three images. Absolute skyline Y differences were 0.94 px median, 4.14 px P95 and 13.56 px maximum for both migrations. The legacy renderer uses dedicated albedo and normal textures. The migrated editor uses a neutral material. The silhouette check is independent of material parity.

A fine dark line remains on the right slope in CUDA. At frame 300 six pixels in X 820–949, Y 250–289 exactly match the background at identical coordinates in Wave 4, fixed Wave 4.1 and adaptive Wave 4.1 on the migrated input. Below row 204 the corresponding whole-width counts are 120, 120 and 6. DX12 has zero. No CUDA mesh evictions occurred in these three trials. This suggests an intrinsic cross-LOD boundary issue. Color alone is insufficient to identify a missing triangle. The adaptive image has no such pixels at frame 125 and six by 210. This is a separate open visual gate even with zero reported traversal holes. No regression image was replaced.

## Release gates

| Gate | Result and outstanding work |
|---|---|
| DX12 | All four native CTest groups passed. The Wave 4 legacy forced/automatic Mountain route remains failed at 1920 by 1080 over 900 frames. Fallback counts differed 42 versus 44 at frame 30. PNGs differed at 240 and 540 and matched at 900. This wave's fixed-camera migration check is a different test. |
| CUDA | 1,136 of 1,142 tests passed in the final suite. Six existing failures remain below. Five disabled TerrainCanvas tests stay excluded. |
| Replacement and camera isolation | No refresh-induced density moves observed. The moving controls and their edit runs had identical unordered admission/eviction keys on both paths. DX12 matched event timing as well. CUDA timing differences preceded input. Stationary DX12 graphical equivalence, complete per-pixel coverage and all pressure combinations remain unproven. |
| Practical quality | DX12 pressure can suppress L0 and still reload many keys. CUDA cut exposure, the Mountain line, geometric popping, cold fine-detail delay, commit stalls and the 7.4 s outlier remain open. No guaranteed tail latency from four samples. |
| Inherited evidence | Retain Wave 4's intermittent compressed-sector equality failure even though the canonicalized sidecar passed. Retain the earlier harness failure, disabled tests, unverified focus loss, multi-DPI, all brush-button combinations, adversarial graphical isolation and simultaneous device and storage failure. No unrelated stability fixes or changed expectations. |

The full reports are `release-tests/cuda.xml`, `release-tests/cuda.txt` and `release-tests/dx.txt`. Prior runs remain in the evidence root, `final/` and [Wave 4](wave4.md#pre-existing-and-unresolved-failures).

| Failing CUDA regression | Observed |
|---|---|
| VirtualGeometryBakeTest.InvalidationTouchesTheSevenNegativeNeighbours | 30 halo chunks, expected 7 |
| VirtualGeometryBakeTest.HaloIsClippedAtTheGridBoundary | 9 halo chunks, expected 0 |
| VirtualGeometryBakeTest.TheBatchIsFinishedWhenTheTickReturns | 0 published bakes or empty results at return |
| StarvedScratchTest.AReBakeTheScratchRefusesLeavesTheOldGeometryStanding | refusal counter stayed at 249 |
| VolumetricBenchmarkTest.SolidChunks | 14,680,064 mismatched voxels |
| VolumetricBenchmarkTest.HeightmapTerrain | 619,457 mismatched voxels |

## Reproduction

Use PowerShell 7 from the integration root with the [Wave 4 prerequisites](wave4.md#reproduction), Python 3.11+, NumPy and Pillow. Fetch LFS assets beforehand. The dedicated legacy comparison needs the original baked `assets/scenes/Mountain.layers/0123456789abcdef.voxel` from the Wave 4 checkout. The migration itself needs only the tracked scene and original R32. Keep each destination fresh and use one GPU process at a time. The baseline trace worktree is available locally or can be recreated by applying `baseline.patch` to an isolated checkout of 744de84. Build that tree with the same build script from the integration tree while located at the baseline root.

```powershell
$base = 'E:/ISOLITH41/validation'
$canyon = 'E:/ISOLITH4/main/artifacts/ISOLITH/Wave4/run-20261225-223933/dx-live.scene'
$root = "artifacts/ISOLITH/replay-$(Get-Date -Format yyyyMMdd-HHmmss)"
$bench = "$root/bench"
$recovery = "$env:LOCALAPPDATA/ISOLITH/$(Split-Path $root -Leaf)"
$builder = (Resolve-Path tools/build_wave41.ps1).Path
& $builder
Push-Location $base
try { & $builder } finally { Pop-Location }
./tools/migrate_mountain.ps1 -Destination "$root/mountain"
./tools/package_wave4.ps1 -Destination "$root/release" -Example $canyon -Mountain "$root/mountain/MountainVirtual.scene"
python -B tools/archive_wave41.py "$root/release"
python -B tools/bench_wave41.py $bench $canyon --baseline $base dx-before-short cu-before-short dx-before-travel cu-before-travel cu-before-mountain
python -B tools/bench_wave41.py $bench $canyon dx-fixed-travel cu-fixed-travel cu-fixed-mountain dx-after-legacy
python -B tools/bench_wave41.py $bench $canyon --packages "$root/release" dx-package-mountain cu-package-mountain
foreach ($task in 'profile-height','profile-voxel','final-short','final-travel','final-height','final-voxel','final-control','final-moving','final-moving-control','final-history-height','final-history-voxel','final-cancel-height','final-cancel-voxel') {
    python -B tools/bench_wave41.py $bench $canyon --recovery $recovery "dx-$task" "cu-$task"
    if ($LASTEXITCODE) { throw $task }
}
python -B tools/test_analyze_wave41.py
python -B tools/analyze_wave41.py $bench
python -B tools/compare_wave41_routes.py $bench
python -B tools/check_wave41_visuals.py $bench
```

The builder also accepts `-DependencyCache` pointing to an existing FetchContent `_deps` folder. Use the Wave 4 fixture directory containing `pose.trace` and `big_scene.trace`. Run the following in a fresh shell after the build for the native regression suites. A nonzero CUDA exit remains expected on this revision.

```powershell
$out=(New-Item -ItemType Directory "artifacts/ISOLITH/tests-$(Get-Date -Format yyyyMMdd-HHmmss)").FullName
$env:LOCALAPPDATA=(New-Item -ItemType Directory "$out/session").FullName
$env:DX12_GEOMETRY_TRACE_DIR='E:/ISOLITH4/main/tests/data'
[void](New-Item out/w4-cu/assets -ItemType Directory -Force)
Copy-Item assets/DamagedHelmet.*,assets/Default_*.jpg out/w4-cu/assets
Push-Location out/w4-cu
try { & ./CudaAlgoTests.exe "--gtest_output=xml:$out/cuda.xml" *> "$out/cuda.txt" } finally { Pop-Location }
ctest --test-dir out/w4-dx -V *> "$out/dx.txt"
```

Each case retains arguments, backend selection, recovery location, engine log and event CSV. Captured runs retain raw viewport and available UI PNGs. Saves can extend the editor past the requested frame count. Frame quantiles use the requested window. The independent camera comparisons use the first 300 frames. Other totals include completion. `updates.csv` records unmatched and superseded updates, `frames.csv` records interval and wait counts, and `pressure.csv` records pool samples. The earlier `probe`, `after`, `timed`, `ssd` and `editors` outputs are retained experiments. Use `release` for the packaged editors.
