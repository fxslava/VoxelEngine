# Wave 8 evaluation

The decision here is for local editor evaluation on a GeForce RTX 5070, Windows x64, driver 595.79. It does not authorize promotion. The branch started at the verified 0.7.1 revision e8b66d42c589b47e00d806df73f5f574386c25fb. The paired captures used the engine at f203e9385ce8362ec95beca3d5d66df33b930483. Subsequent commits update replay tools, packaging, documentation and evidence only.

| Gate | Decision | Evidence and limits |
| --- | --- | --- |
| Direct lighting | GO | HDR sun, temperature, exposure, material normals and moving sun sequence ran in both editors. |
| Shadows | GO | The open-shaft direct footprint has 97.69% intersection over union with its projected reference. The overhead blocker outside the camera produces 97.92% overlap. Casters must be in the resident cover. |
| Hierarchical probe residency | GO | Four independently spaced levels, signed page tests, bounded admission, wrapped addresses, fallback and camera travel. The 1 MiB test is limited to 64 bricks. |
| Diffuse indirect lighting | GO | Two materials, a sky-disabled chamber, nonzero around-corner bounce and an independent 49-point reference. This is a local first bounce. Tight corners and thin features remain sensitive to pitch. |
| Regional invalidation | GO | Both editors exercised opening, undo, sculpt, redo, bake and visibility changes. Delayed CUDA mesh replacement can outlast the first queue drain. |
| Backend compatibility | GO | Separate Release configurations executed on the same adapter. DX12 also ran the edit sequence with the D3D12 debug layer. A non-NVIDIA device was unavailable. |

## Matched-camera results

The gallery contains six recorded runs with raw PNGs, editor logs, profile dumps, replay commands and hash checks. All scene inputs are isolated copies. MountainCaves uses terrain revision 288, including its material recipe, field and exact terrain journal. The test chamber was created through live procedural subtraction. Neither the user scene nor its journal was edited.

The chamber uses a white overhead source, no sky, a white 0.6 receiver and a red or neutral floor. Moving the material plane changes the reflector only. A 96 × 96 Gauss–Legendre quadrature integrates direct irradiance from the 8 × 8 m sunlit patch at 49 back-wall positions. It is independent of shader visibility, probe layout and interpolation. The comparator reverses gamma 2.2 on linear-clamp, zero-EV captures. The Lambertian reference omits specular loss and the rounded voxel boundary. The 48 × 48 check differs by less than 1e-12.

| Measure | CUDA | DX12 |
| --- | ---: | ---: |
| Relative RGB L1 error, red floor | 8.15% | 6.44% |
| Relative RGB L1 error, neutral floor | 4.90% | 7.41% |
| Mean absolute wall change over 12 frames, linear RGB | 0.000137 | 0.000031 |
| Recess direct peak / indirect peak | 0 / 0.02776 | 0 / 0.02776 |
| Peak indirect before opening | 0 | 0 |
| Peak indirect 35 frames after undo | 0.000262 | 0.000107 |
| Peak indirect 240 frames after undo | 0.000005 | 0.000023 |
| First submission drain, open / close | 11 / 12 frames | 11 / 12 frames |
| Canyon return vs initial mean absolute display difference | 0.00380 | 0.00390 |

On CUDA the wall was still black at +12 frames after excavation, then reached 0.0966 mean linear red by +24. At +14 frames after undo 1.59% of pixels still exceeded 0.001, with a peak of 0.1304. Both backends had zero pixels above 0.001 by the +35 checkpoint. An empty submission queue alone does not establish convergence.

After travel, the underground material view remained nonempty while direct, indirect and combined were all black at frames 680–683. One earlier CUDA teleport showed a transient gap in the mesh at frame 483. Of 765 bright pixels, 85.5% matched the sky within two RGB levels. The repeat did not reproduce that gap. The distribution includes the earlier capture in Reports/Streaming. Geometry and material streaming can show temporary holes or neutral fallback during travel. No lighting-only prefetch has been added.

## GPU cost

960 × 540 scene target. The following numbers are median GPU milliseconds for static frames 90–133, or 250–293 at the entrance. The chamber used 512 jobs per frame and the landscapes used 128. See Gallery/metrics.json for p95 and the traces for the complete sequence.

| Scene | Backend | Resident pages | Shadows | GI update | Composition |
| --- | --- | ---: | ---: | ---: | ---: |
| Canyon | CUDA | 125 | 1.027 | 0.768 | 0.437 |
| Canyon | DX12 | 125 | 1.538 | 0.976 | 0.437 |
| Chamber | CUDA | 142 | 0.777 | 0.787 | 0.403 |
| Chamber | DX12 | 142 | 1.431 | 1.061 | 0.392 |
| Entrance | CUDA | 161 | 0.911 | 0.747 | 0.396 |
| Entrance | DX12 | 161 | 1.321 | 0.908 | 0.395 |

The switched Canyon comparison uses the same camera. Median sums across the measured passes increased by **2.188 ms CUDA** and **2.878 ms DX12** from frames 432–475 with shadows and GI off to 554–597 with both enabled. These are GPU pass deltas. They exclude UI, capture readback, startup and CPU scene preparation. Active payloads were 64 MiB D32, 16 MiB probe atlas and 64.25 MiB surface capture, plus frame-local buffers and driver overhead.

## Reproduction

Run from the integration root. Use the leased adapter lock around editor runs. Run tests that write terrain only on independent copies. The validation script copies each selected package to the output directory before running. The PowerShell build wrapper tools/build_wave41.ps1 supports a local dependency source cache. The evaluation used its Release Ninja configuration and the EditorApp target, with VOXEL_ENABLE_CUDA set independently to OFF and ON.

~~~powershell
foreach ($mode in 'dx','cu') {
    cmake --build out/w4-$mode --parallel 7 --target EditorApp ProbeSchedulerTests TerrainPhysicsTests EditorShortcutTests
    ctest --test-dir out/w4-$mode -R '^(TerrainPhysics|ProbeScheduler|EditorShortcuts)$' --output-on-failure
}
./tools/package_lighting.ps1 -Destination ../NewReview -Scenes ../validation/scenes -Archive
# Inside isolith_slot.ps1 benchmark
python -B tools/lighting_replay.py ../NewReview ../NewRuns
python -B tools/lighting_gallery.py ../NewRuns ../NewGallery
~~~

For the additional editing pass, copy each package and run LaunchLightingCanyon.cmd with --headless-size 960 540 --headless-camera 0 544 -28 --headless-pitch 0.55 --headless-pivot 30 --terrain-script <absolute-path-to-lighting_edits.json> --capture-dir <private-output> --save-scene <private-output>/review.scene --save-after 533 --exit-after-frame 545. Add --debug-layer in DX12. The script edits Canyon height layer 1 and a new voxel layer. Allow extra frames for the asynchronous save. Both outputs preserved azimuth 120°, elevation 68°, exposure +0.5 EV, Reinhard, density 1.5 and 256 updates per frame.

See the [architecture](architecture/hierarchical-lighting.md), [scheduler](wave8-probes.md) and [manual guide](wave8-lighting-guide.md).
