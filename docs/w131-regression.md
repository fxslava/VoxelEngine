# Wave 13.1 on Intel UHD 630

This development branch starts at the Wave 13 implementation bf3c2734 and includes the later handoff b1f13343. All seven original worker tips are contained in that history. S02 remains held. The slot manager has no ownership transfer action. The private development checkout is S03, session w131-01a2c677, branch feature/w13.1-material-authoring. The lease records the verified implementation commit as its base. All S03 worktrees were fast-forwarded to the handoff before editing.

## Review

Open the slot's reports/index.html for original images and a movable divider. LaunchMountain.cmd and LaunchMountainCaves.cmd use the normal cameras. MaterialsMountain.cmd opens the material workspace at the ridge. The launchers validate the lease, branch and input manifest, isolate editor settings, enable DRED and acquire the adapter lock. Close one editor before opening another. The build uses Release with VOXEL_ENABLE_CUDA=OFF. Its FetchContent inputs use the read-only S02/deps sources. Preserve S02 for rebuilding. Runtime content resolves through the verified primary and Git LFS input map. Scenes, journals and preferences are private to the development run.

[Controls](w13-editor.md) · [Material authoring](w131-layers.md) · [Palette compilation](w131-assets.md) · [Placer](w131-placer.md) · [Inspection](w131-cuts.md) · [Alpha mapping](w131-alpha.md)

## Data flow

The Asset Manager indexes files, verified mapped inputs, document assets and technical primitives. A geological asset has a portable v2 representation and no terrain references. Scene-level assignments select the fallback, ordered geological rows and distribution records. The preview reads a working copy. Publication copies the selected asset into the terrain document, increments its revision and invalidates affected mask footprints. Only the current revision enters each frame upload. Scene replacement clears per-document history. The same geometry is reused across material changes.

A preview uses a private 96 by 96 interactive texture, 192 by 192 refinement texture and 272 by 168 shaded output. The first update samples a complete interactive atlas. The next four dispatches write 48 rows each. Each visible frame evaluates at most 9,216 generator samples for the preview. Shape, generator, radius or parameter changes supersede unfinished work. A partially refined atlas never reaches the lighting pass. The view and light can move during refinement. A stationary camera and completed sample record no further preview dispatches. The terrain pool, feedback, requests and stamps are independent. GPU resource transitions and ImGui rendering share the ordered graphics command list. No synchronous readback is needed.

On terrain the [Wave 13 publication protocol](w13-page-invalidation.md) still separates camera and BrushFirst work. P14b, CoverageFirst, a 600 µs camera target and 8× feedback per axis remain the defaults. The target covers variable generation work and does not guarantee frame time. Changing the generator requires a new base of compatible pages. An edit spanning a large mask can temporarily expose coarser ancestors.

## Device investigation

The workstation reports Intel UHD Graphics 630 driver 31.0.101.2141. Three S02 failures in reports/brush/brush, reports/physics-final/Mountain/reopened and reports/ordered/Mountain/stock recorded DXGI_ERROR_DEVICE_HUNG (0x887A0006). Each failed during Mountain warm-up. These logs do not establish that a material slider, a collision task or a particular dispatch caused removal. DRED returned 0x887A0004 with no usable list or fault address. The native entry point recognized --dred but ignored the ISOLITH_DRED environment variable used by the physics harness. The variable had been handled only on a different compile path.

The native entry point now accepts either form before device creation, requests breadcrumb context when available, and records the last available marker per incomplete command list. Planning, each generation domain, scatter, repairs, detail and preview sampling have distinct markers. The existing diagnostics also report removal reason, incomplete lists, fault address and live and recently freed allocations. Retain the runtime logs/dx12-errors.log and dx12-session.log along with each failing run. No Windows timeout or driver setting was changed.

* The renderer uses per-backbuffer allocators and dynamic uploads after its graphics fence. The geology ring replaces a grown field view only on reuse of that retired ring. The new preview keeps fixed textures across revisions and transitions them on the direct queue. No per-edit descriptor replacement is necessary. A separate shutdown hazard in asynchronous asset decode was addressed by joining loaders before retiring the upload queue.
* The planner and repair stages use UAV barriers, and the argument buffer transitions from UAV to indirect and back. The two domains target disjoint slots. The argument writer checks total and camera counts against the two grants before subtraction, and detail dispatches cannot exceed pool capacity. The existing retired counters check grants. Field and page directory probes reject malformed masks that could wrap an inclusive counter. Authored material loops have a bound of eight simultaneous masks and sixteen minerals per component.
* The comparison build at b1f13343 ran the production slope input route and two material replays with --dred under reports/baseline. Its first camera grant was 2,059 pages and the slope bake took 19.64 ms. This is elevated work, far short of demonstrating a timeout. An intermediate policy that tracked the full measured UMA cost throughout each run restricted the grant to 56 pages on the ridge, delaying visible detail. The delivered policy bounds initial UMA demand with a 3 µs estimate and lets the established CoverageFirst ramp restore throughput. No timeout threshold was raised.

### Reproduction with breadcrumbs

The first Mountain placement replay on the intermediate build 3c18de9f stopped after input frame 8, before clicking or committing a placement. In reports/placer1/engine.log the native removal reason was 0x887A0006. Both DRED queries succeeded. A page fault at GPU VA 0xb802cf23d000 had no associated live or recently freed allocation. The Vista streaming list 0x2d14e539df0 had retired 3 of 25 operations. The next operation was the first density dispatch after the graph begin and transitions. It used slot 0, eight pages, 689,024 uploaded bytes and no sweep or CSG nodes. Graphics had retired 0 of 120 operations and the two private sampler lists were at 0 of 2 and 0 of 6. The evidence places the failure during concurrent cold streaming, before a tool edit. It does not uniquely attribute the fault to that dispatch or rule out a separate edit-time failure.

Commit d3a7761a replaces lengthless root addresses in the density path with raw SRV and UAV views sized for the upload and pool. Each retired slot gets its own descriptor storage. Shader guards bound page counts, destination slots, byte offsets and source table reads. A frozen-only shader handles pages with no dynamic operations. Terrain with edits keeps the full evaluator. DRED sessions log list, slot, range and variant for correlation. Replays below exercise both variants on the same adapter. A passing series cannot exclude intermittent removal. If it recurs, retain the first error log before the next editor launch and correlate the last density upload with the DRED list and address.

## Verification

The build and device checks use separate intervals. All device tests use the shared adapter lease. The test scripts expect fresh output paths under the slot. The gallery references the original PNGs and identifies the executable digest for each comparison. Intermediate captures retain their original executable identity.


### Native Release evidence

The first build with bounded density access used EditorDx12.exe SHA-256 `a92be7e847361b1a1f2e6bfc297c0ee0e976bd1ed0c2253cfb464cce03c73fb0`. All report paths below are relative to the S03 reports folder.

* cpu.log and fieldtests.log cover v1 migration, stack round trips, shared references, color remapping, support at 13 LODs, field mapping and history. EditorShortcutTests passed 36 tests and TerrainPhysicsTests passed 26. The DX12 density run in density.log passed all five CSG modes, 5,445 face comparisons and a 360,448-sample compressed bake with overlapping edits, cancellation and supersession. The debug layer reported no errors.
* stress2/stability.json and materials.csv cover 957 frames at the Mountain ridge. The panel model performed 512 draft updates in 64 groups with 64 Apply commands and 12 undo/redo pairs. Exactly 64 frames invalidated terrain. No edit grant or total budget was exceeded and no feedback overflow occurred. The last Apply was at frame 556. Dirty pages reached zero at frame 802 and the final frame had 82,419 requests and 82,419 hits. The shorter intermediate stress1 trace stopped with 11,079 dirty pages after 180 settling frames. Allow large affected footprints time to refill.
* During that stress interval the median and 95th percentile camera bake took 244 and 2,990 µs. Edit bake measured 2,017 and 3,492 µs respectively. The 600 µs camera target can be exceeded. The profiler's 382 GPU frame samples had a 61.1 ms median, 67.6 ms 95th percentile and 74.9 ms peak. This includes normal rendering, streaming and profiling. It does not measure isolated preview latency. The stress harness drives panel commands directly. Separate input replays use ImGui mouse and keyboard events.
* stressDebug/stability.json covers a second 525-frame route on the original failure slope with D3D12 validation and DRED enabled. Twenty Apply commands and four history pairs produced exactly 20 invalidating frames. The last was at 204. All dirty pages cleared at 512. The layer issued three #1328 warnings that initial buffer states were ignored in favor of COMMON. It reported no errors. The debug run's median camera bake was 2,356 µs.
* The placer2 route revisited the failed Mountain start, used the Box technical asset, stamped, pinned, rotated by 0.96 radians, cancelled another placement, traversed history 2 → 1 → 2 and selected Move. Both saved IDs and transforms matched after a cold reopen. mesh2 exposed a pre-existing rejection of all mesh assets by the native terrain validator. It blocked both further hits and saving. That failed replay is retained.
* cuts2/cuts.json checked all three section axes and both box signs. The six normal samples had their primary channel at 1 or 255 and the other two at 186. The inverted interior reversed the normal. Box feedback had a median of four IDs and the visibility trace had zero invalid IDs. The lit interior exhibited material variation and the residency check passed. The first fieldinput2 replay exercised modes and paint but missed the row click while Sculpt Layers covered it. The revised test opens a private layout with the field tab exposed.
* local2 and world2 exercise Canyon with an inverted Clay mask. Held and moving strokes both committed. Four analytic comparisons with 32,768 samples each measured maximum errors of 0.00000712 and 0.00000200 for local held and moving cuts, and 0.00000987 and 0.00000348 for the corresponding world cuts. The separate Mountain brush input pass checked shortcuts, history, gesture capture, flight, tool restoration and inspection independence.

### Mesh and field validation

Source through ddb0e380, EditorDx12.exe SHA-256 `21e60b476f1c99f3a736c2e3aba0c4e2f5c8100d591a42283aef6708de58e753`. The only production code change from the preceding series removes the blanket mesh rejection in dxcompute/density.cpp. GeometryPass draws meshes independently of density. density3.log records a native pass with a mesh present during CSG edits, a mesh transform without density invalidation and no debug-layer errors.

* mesh3 recorded two helmet placements at 0 and 0.96 radians, two pins, a cancellation, undo and redo. Both scene records matched after reopening. Inspection of the image uncovered excessive light across the helmet. Its glTF emissive factor of (1, 1, 1) was applied without the source image. The subsequent change adds an optional emissive URI to external and inline material data, loads the image with the existing texture path, suppresses emission during loading and shades mesh pixels with the geological light in the isolated view. Previous untextured materials keep their constant emission.
* fieldinput3/input.csv shows field 1 deselected at frame 21 and reselected at 30, both in Lit. Selected and Composite were active at 45 and 64. Returning to Lit kept the section enabled at 87. The Lit paint gesture at 116 changed the field revision from 1 to 2. Selecting a field no longer forces an overlay.
* author2/validation.json passed the material workspace replay, a 32-frame ridge paint stroke, two shared masks, eight embedded assets, six assignments, default preservation, P14b and P7a previews and cold scene reload. The edited granite preview changed by a mean absolute 5.54 grayscale levels across the measured area. This checks visible changes in the preview.
* contact2/physics.json records four successes with zero contact losses or failures. The Mountain sweep hit the starting slope, replaced 48 colliders during the cut and reached Y 67.94 through the opening, including on reload. The cave capsule hit the roof at Y −29.26 before and after reload. Both saves contained terrain data.
* stress3 repeated 32 cycles on the ridge, reaching revision 46 and zero dirty pages at frame 544 of 701. All Apply frames matched the invalidation and publication records. Its profiled GPU frame median was 62.0 ms and its peak was 134.0 ms. Other sessions used the workstation during development. Treat timings as observed runs, without assuming isolated CPU load.

### Delivery candidate

Release source through 6479cd43 including the emission map fix in a2ec948c and isolated-light shader in d3c9fda0. Subsequent changes only update documentation and gallery presentation. The build log is emission.log. The following SHA-256 digests identify the tested files.

| File | SHA-256 |
| --- | --- |
| EditorDx12.exe | `2c0da4b3b8380ed131dfd3d020eb82e549f50d5140299ee386d31c5333605b66` |
| shaders/lighting.hlsl | `c1e46b2241d9a092f98218db53a7c41814fbc9ebacb696c130a5e8068e2bb56c` |

* EditorShortcutTests4.log and TerrainPhysicsTests4.log record 36 and 26 passing tests on the rebuild.
* mesh4/placements.json records both helmet entities, including the emissive texture. The cold reopen and second save preserved all properties exactly. Frame 94 shows the pinned translucent placement beside the first stamp. Frame 85 in the reopened run shows both surfaces.
* stress4/stability.json records a 701-frame ridge run with the D3D12 debug layer and DRED. The 256 draft updates produced exactly 32 invalidation frames, all matching Apply. There were six undo/redo pairs. The last Apply was at 300 and the last dirty page cleared by 508. No grant violations, feedback overflows, removal or validation errors occurred. The same three #1328 warnings remained. The GPU frame median was 62.4 ms with a 66.3 ms 95th percentile and a 92.0 ms peak. Median camera bake took 1,935 µs and edit bake took 2,297 µs. The adapter can exceed the camera target considerably during wide invalidation.
* caves4/physics.json repeated the cave roof sweep, save and cold reopen on the delivery build. Both passes had 87 pages, zero pending pages, zero losses and zero failures. The capsule stopped at Y −29.26 and −29.27 respectively.
* Across the four post-density-change runs stress2, stressDebug, stress3 and stress4, all 148 Apply commands and 1,184 draft updates completed without removal. The last 32 Apply commands were on the delivery build. Each trace cleared the pending dirty pages.

## Repeating the focused checks

From the S03 integration checkout, choose fresh report subdirectories. Keep builds separate from the adapter run and close the manual editor first. The launchers already acquire the adapter lock. For command-line replay use the same lease directly.

```powershell
$slot = 'C:\ISOLITH\Slots\S03'
$env:TEMP = $env:TMP = "$slot/tmp"
$lease = @{Slot='S03'; Session='w131-01a2c677'}
& 'C:/ISOLITH/isolith_slot.ps1' benchmark @lease -Run {
    Set-Location "$slot/integration"
    $env:ISOLITH_DRED = '1'
    py -3.12 -B tools/w131_stability.py ../reports/review-ridge --cycles 64 --settle 400
    if ($LASTEXITCODE) {throw 'Ridge check failed'}
    py -3.12 -B tools/w131_placer.py ../reports/review-mesh --wide --mesh --reopen
    if ($LASTEXITCODE) {throw 'Mesh check failed'}
}
```

For the debug route add `--debug --slope` to the stability command and use a new directory. Rerunning the checks with `--verify-only` on a retained stress directory also requires the original cycle count. See the linked feature guides for the input replays. The gallery generator runs without a device and keeps the original images in place.

## Scope of review

The native DX12 Release configuration was exercised on this Intel adapter. The CUDA backend and the optional derived real-mask grass pass were not requalified. Isolated geology intentionally suppresses grass. Distribution assignments are authoring records for future spawning. The current mesh loader uses the first triangle primitive and first material and resolves external images. Placer draws a projected translucent overlay that can show through terrain. World tiling changes planes at dominant-axis boundaries. Old presets retain their previous centered coordinates. A large Apply can leave temporary coarse areas while regeneration progresses. Driver removal can recur even after successful stress and cold-start runs.
