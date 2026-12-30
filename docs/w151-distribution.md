# Wave 15.1 · Voxel-native Distribution

## Evaluation on the RTX 5070

Open **index.html** in the lease root. Choose a capture group and drag the divider for paired images. The frame charts below it switch between the stationary ground view and flight. Use the **instances** and **patches** rows to distinguish mesh and card counts from blade patches. Raw profiles, receipts, screenshots and CSV traces are in **reports**. The editable scene and its companion layers are in **demos**. Use Save As for experiments.

| Goal | Launch from the lease root |
| --- | --- |
| Compare stock mixed vegetation | LaunchControlMeadow.cmd and LaunchMeadow.cmd, one at a time |
| Inspect a distribution and its billboard | LaunchInspector.cmd or LaunchControlInspector.cmd |
| Compare blades, caves, painted masks, Simplified, LOD colors or pressure | LaunchGrass, LaunchMountainCaves, LaunchPainted, LaunchSimple, LaunchLOD or LaunchStress, each with a Control counterpart |
| Visit all nine authored views or fly from the meadow underground | LaunchTour.cmd or LaunchFlight.cmd |
| Edit the saved scene at a specific pose | Launchstacked, Launchroof, Launchupper, Launchlower, Launchwall, Launchceiling, Launchsculpt or Launchsolid |
| Inspect the alternate hanging limestone | LaunchStalactites.cmd |
| Watch excavation or a translated CSG with history | LaunchExcavate.cmd or LaunchMove.cmd |
| Exercise dense overlapping layers with stock LOD distances | LaunchSaturation.cmd |

All launchers use the adapter lock. Close the active editor before opening another one. The guided Tour, Flight and Saturation previews use the fixed viewport and stretch the frame schedule for viewing. Timing receipts use the original schedules. The stock comparison launchers force the placement path for the session. Use an Understory pose launcher to edit the saved **Voxel surfaces (all layers)** setting with no override.

The [authoring walkthrough](w151-understory.md) covers Asset Manager, Placer, Distribution Layers and Brush Manager. The ordinary saved scene uses the nine Wave 15 assets. The optional limestone library tapers all three mesh LODs of the existing Rock and transforms their normals. Its stale billboard is disabled. The source collection and comparison library are unchanged.

## Decision and tradeoffs

Wave 15 locates each XZ cell using Mountain.grass.f32 and corrects near the projected outdoor surface. A single seed cannot address multiple heights. [Triangle sampling](w151-triangles.md) provided area weighting but retained zero of 4,096 identical locations after retessellation. The [density investigation](w151-density.md) tested quantization, gradients, slab loss and boundary ownership. The [residency design](w151-residency.md) combines conservative Vista occupancy with private composed L0 pages. Both blade and mesh dispatches consume world-space roots from signed iso-crossings. It requires no resident render triangles and no grass height seed. The underlying Mountain terrain still requires its own hybrid data.

There is one winner per lane per cube. Close parallel surfaces can compete. Oblique coverage decreases and features absent from the sampled field cannot be recovered. The trilinear surface can differ locally from the displayed mesh. Expect temporary holes when residency budgets bind, especially immediately after edits. Negative feedback is delayed. A 32-bit variation hash is unsuitable as a unique persistent database key. The historical height path and the new volume path switch scene-wide. Switching can reposition plants. Seamless mixed-region ownership, reuse of a compact crossing cache from geometry and full runtime qualification of a separate pure-voxel world remain open.

## Native DX12 Release measurements

The unmodified control was 6c2ae5a2, descended from 1b9e98d1 and d607406f. The timed integration renderer was 8a8c08ed. Later changes cover tests, launchers, analysis, documentation and demo scripts. Receipts include executable hashes. The collection passed SHA-256 checks for all 100 LFS entries. The control imported nine distributions and the bake verifier checked 58 views including tint, depth, normals and alpha coverage.

RTX 5070, Ryzen 5 7500F, CUDA disabled, VSync off and no limiter. Each pair uses one independent run per side with identical camera actions. All 71 stock camera positions passed the terrain audit on both scenes. Captures ran separately. The 75-frame flight P99 is the maximum. GPU times span the top-level graphics timestamps and exclude work on other queues outside those bounds. Read [metric definitions](w151-metrics.md) before comparing percentiles. The 16 ordinary pairs cover both scenes, both resolutions, mixed and procedural-only vegetation and both lighting modes. The gallery also includes one matched pressure pair and three single-sided diagnostics.

| Mixed flight | Control GPU P50 / P95 / P99 ms | Voxel GPU P50 / P95 / P99 ms | CPU P50 ms, control → voxel | Vegetation P50 ms, control → voxel |
| --- | --- | --- | --- | --- |
| Mountain Full 1080p | 6.975 / 7.428 / 7.736 | 7.027 / 7.455 / 7.708 | 7.245 → 7.266 | 0.685 → 0.910 |
| Mountain Full 1440p | 10.721 / 11.420 / 11.629 | 10.367 / 11.472 / 11.605 | 10.960 → 10.579 | 0.882 → 1.055 |
| MountainCaves Full 1080p | 6.924 / 7.577 / 7.631 | 6.998 / 7.724 / 7.976 | 7.116 → 7.272 | 0.680 → 0.895 |
| MountainCaves Full 1440p | 10.508 / 11.252 / 11.426 | 10.717 / 11.520 / 11.615 | 10.751 → 10.956 | 0.905 → 1.110 |
| Mountain Simplified 1080p | 1.991 / 2.270 / 2.450 | 2.860 / 3.416 / 3.530 | 2.197 → 3.015 | inactive → 0.950 |
| Mountain Simplified 1440p | 2.808 / 3.331 / 3.438 | 3.996 / 4.733 / 4.901 | 3.069 → 4.253 | inactive → 1.129 |
| MountainCaves Simplified 1080p | 1.996 / 2.338 / 2.492 | 2.860 / 3.388 / 3.559 | 2.157 → 3.041 | inactive → 0.899 |
| MountainCaves Simplified 1440p | 2.822 / 3.234 / 3.528 | 3.983 / 4.682 / 4.996 | 2.990 → 4.224 | inactive → 1.106 |

The original Simplified path skips vegetation. Voxel mode with no mask admits all suitable surfaces, so identical settings produce different coverage. Full mixed 1080p Mountain median submissions grew from 5,315 to 21,238 patches and 1,700 to 6,789 meshes plus cards. The voxel path submitted 308,327 triangles. Original mixed traces lack per-asset triangle totals. The integrated height fallback reproduced the two median counts and recorded 119,900 triangles. Treat small total-frame differences as run variation.

### Where the time and memory went

For that voxel flight, median placement was 0.030 ms, blade geometry 0.295 ms, grass raster 0.067 ms, mesh raster 0.197 ms and cards 0.016 ms. CPU discovery including preparation and tagging took 132 µs. Median turnover was 24 cubes per frame. Selection reached the 1,024-cube cap. Across frames generating new candidates, including warm-up, median throughput was 224 million lanes/s, 1.14 µs per 256-lane group and 1.30 µs per composed page when active. Median empty lane rate was 79.0%, dominant-axis rejection 37.6% and competition loss 0.71%. These have different denominators.

The fixed blade and candidate pools amortize to 94,720 bytes per full group at capacity, or 370 bytes per lane. The separate density pool is 35.09 MiB and mesh storage 30.01 MiB. Process-local DXGI samples peaked at 1,908 MiB on control and 1,819 MiB on voxel. Periodic sampling can miss short allocation peaks.

The matched high-density 1080p pair drew 10,289 → 45,185 meshes and cards with 32,941 → 141,973 blade patches at median vegetation cost 1.442 → 2.948 ms. A separate saturation run raised all nine species to density one with overlapping eligibility. At peak submission, frame 81 with original 14/32/60 m bands had 243,329 LOD 1 meshes, 385,062 LOD 2 meshes and 702,415 billboards. That is **1,330,806 instances** plus 150,111 patches, 9,759,794 triangles overall, 15.143 ms vegetation and 20.110 ms graphics. The 75-frame medians were 1,156,874 instances and 15.916 ms vegetation. A shorter 7/16 m diagnostic reduced that peak frame to 4,099,907 triangles and 10.821 ms vegetation. Indirect submissions can be occluded or cover no final pixels. This intentionally overlapping workload only measures capacity.

### Stability and edits

The outdoor fingerprint covered 2,417 roots. It held across flight, disappeared at zero resident pages and returned after eviction with identical count, XOR and sum. The saved Understory route passed nine still and 177 swept clearance samples at 22 cm. Its 177 flight frames measured 6.089 / 6.859 / 7.359 ms graphics and 0.959 ms median vegetation. With the private grass seed moved aside the same route matched per-frame anchor fingerprints, root counts, mesh triangle counts and near draws. The fixed probe does not exhaustively verify every plant.

Injected density, erase and tint presses reached changed renderer return in 6.889 / 5.667 / 5.428 ms on control and 6.354 / 5.139 / 5.551 ms on voxel. Scanout is excluded. Density edits rechecked four of 1,024 voxel groups. Tint rechecked none. Neither rebuilt candidates or blade geometry. Excavation withdrew eight of 106 pages and CSG motion one of 105. Undo and redo restored the corresponding sampled root counts and fingerprints. The scripted excavation itself took 175.6 ms, undo 21.8 ms and redo 27.3 ms. Interactive excavation latency remains a risk.

The original scene build receipt stops before its exit field because an exact comparison rejected a serialized float. The editor log records a successful save and shutdown. The corrected tolerance check and independent reopen, camera audit, captures, history and seedless replay all passed. The original receipt is retained.

## Reproduction in a fresh sparse lease

Use the registry-aware workspace scripts and an integration branch containing this work. Keep the control worker at the verified archive base. Fetch and check out only Wave15Vegetation/** via Git LFS in integration. Use Python 3.11+, NumPy and cbor2. Resolve both worktrees with the host isolith_dev.py and run tools/w11_mountain.py in each. Use the pinned dependency sources with tools/isolith_build.ps1 under the slot build lock for each native Release editor. Run tools/w151_check.ps1 with the same -Sources argument inside that lock. Keep TMP and TEMP inside the slot.

From integration, run each phase once in order. The suite serializes renderer runs under the slot adapter lock. Control requires an empty bake destination. Use a fresh lease for new evidence. Report can be repeated on the existing results.

~~~powershell
foreach ($phase in 'Control','Voxel','Pressure','Demos','Seedless','Report') {
    ./tools/w151_suite.ps1 $phase
}
Get-ChildItem ../Launch*.cmd | ForEach-Object {
    ./tools/w151_launch.ps1 -Variant ($_.BaseName.Substring(6)) -Verify
}
~~~

The final report verifies collection content, engine hashes, camera correspondence, visibility, stable regeneration, mask changes, saved scene structure and regional history. Review reports/validation.json, reports/metrics.json and reports/evaluation.json with the individual engine logs. CUDA, a full Wave 14.2 regression suite, and installer qualification are outside these native measurements.
