# ISOLITH 0.8.1 · Cinematic rendering

## Baseline and scope

The local development checkpoint was `4ca2268798b97b96f5aa418cc5fc772d955993e1`. Its Git tree `74149ed449dd0e5f6f849190d835e624db4aa128` matches `d800132` and the local 0.8.0 build manifest and Integration.md. The histories of procedural modeling (`e8b66d4` merge), splines (`1720bab13a0195df83d971da89b6de6e84998935`), stability (`2e81ace`) and lighting (`50d7118b0b465c9dea647d544967d89f77efc132`) are all ancestors. S03 integration, effects, sky, controls and the instrumented timing checkout started there. The primary workflow checkout and its outstanding documentation edits are separate.

Both editors run the same HybridPipeline. CUDA or DX12 Compute produces terrain geometry. The virtual material atlas and the near/far cache policies retain their existing owners. No atmospheric CUDA kernel, new residency rule, synchronous meter readback or change to the frame fence protocol is required.

## Frame order

1. Geometry and indirect voxel raster fill albedo/metalness, normal/roughness, emission/material AO, world position plus coverage, and velocity. MainDepth remains the raster depth attachment. Positive view Z is forward. The camera view uses left-handed coordinates, +Y up, and Halton offsets applied to the projection. Terrain normals are geometric at this point. Material relief is resolved later.
2. The terrain pass also captures four light-space depth regions and a conservative local grid. The existing scheduler owns probe pages, invalidation, update budget and history. Column projection continues for fog if GI is enabled but no probe pages are scheduled. Camera altitude modifies the atmospheric column. Sun and sky parameters enter the probe key but moving droplet noise and the editor lamp do not.
3. The material pass and view-depth pyramid feed deferred composition. Horizon search and joint bilateral reconstruction generate skylight visibility. Surface GGX, material decoding, first-bounce probe transport and direct light use the shared sun direction and atmospheric transmission. Atmospheric perspective, local density and shadowed scattering are integrated together. The old distance blend runs only with the atmospheric layers disabled. Diagnostics bypass downstream effects where appropriate.
4. The FP16 scene stores pre-lamp luminance in alpha. The lamp contributes only to RGB, so neither the probe atlas nor automatic light activation sees its own illumination. A 32 × 18 grid of 64-thread groups samples a 4-pixel lattice into 64 logarithmic bins spanning −14 to +6 EV. One reduction clips the two percentile tails with fractional boundary bins, targets 18% grey and applies linear EV compensation. The bounded exponential response has independent rates and a small deadband. A black-room guard returns gain toward unity. The histogram shows retained bins in teal and the log mean in gold. Manual EV is independent.
5. The bloom pyramid and meter read scene lighting before the grid, cursor, debug boxes, particles and ImGui. This keeps tools out of the optical passes. The tradeoff is that the later additive particle pass does not bloom. Existing TAA resolves scene RGB with velocity and the prior surface range in alpha. Reprojection rejects offscreen history, depth disagreement and sky/surface changes. It limits history to the current neighbourhood and reduces its weight in motion or high contrast. Sky uses matrix reprojection. Both the AO rotation and volume step offset share this resolve. Bloom receives its own spatial low pass before the resolve, with no second temporal accumulator.
6. Thresholded glare is additive. Threshold-free glare uses a convex mix. Gain is applied once to linear radiance, followed by ACES, Reinhard or clamp and the existing display power of 1/2.2. The viewport and UI are composed after tone mapping. Raw scene inspection is a display-mapped view of the linear shaded scene before atmospheric perspective and editor lights. Depth uses logarithmic distance. Material and geometry inspections remain available independently.

## Resource ownership

The graph orders whole-texture UAV, pixel SRV, compute SRV and RTV transitions. Independent levels avoid subresource aliasing. Frame-local constants use the existing 256-byte-aligned upload ring. The 24-vector extension starts at byte 512 of b3. Each point-light SRV now belongs to one fenced frame. Two 65 × 1 RGBA16F eye-state surfaces alternate on the direct queue. The 64 × 576 R32F scratch texture costs 144 KiB. No new full-resolution history is needed. TAA uses the original RGBA16F ring. A skipped frame, resize, cut, projection change, scene change or abrupt lighting switch discards incompatible history. Replaced terrain is also tested per pixel. The editor and shared renderer budget 36 RTV slots per retained frame. The target pool retires resized allocations under its existing queue fence.

GraphMemory samples allocation sizes and the D3D12MA local budget estimate every 30 frames. Persistent and transient columns cover pooled textures, including retained idle entries. Histories are a subset of persistent textures. Atlas and CSM are separate allocations. The sampled local peak includes process resources beyond the graph and can miss short spikes. See cinematic-effects.md for the logical AO and bloom budgets and cinematic-atmosphere.md for fog history and optical approximations.

## Reproduction on Windows

Follow the [demo setup guide](demo-setup.md) for the current Git LFS checkout, dependencies and MountainCaves launch. Packaging reads the tracked assets/scenes tree. MountainCaves retains terrain revision 288, snapshot 47b015f24c1fe1db. Use a fresh output directory for each package.

~~~powershell
git lfs pull origin
python -B tools/verify_demo_assets.py
./tools/build_cinematic.ps1
foreach ($m in 'dx','cu') {
    ctest --test-dir out/w4-$m -R '^(EditorShortcuts|ProbeScheduler|SplineSweep|TerrainPhysics)$' --output-on-failure
}
./tools/package_cinematic.ps1 -Destination ../Delivery
foreach ($edition in 'DX12','Portable') {
    Expand-Archive -LiteralPath "../Delivery/Packages/ISOLITH-0.8.1-$edition.zip" -DestinationPath "../Extracted/$edition"
}
~~~

## Historical performance comparison

Only the historical comparison needs the archived baseline and timing packages. Launch device jobs only through the primary checkout's `tools/isolith_slot.ps1 benchmark -Slot S03 -Session $env:CODEX_THREAD_ID -Run { ... }` with the active session ID. Change directory to the integration checkout inside the block. Each command below runs serially. The baseline image comparison uses the unmodified extracted Wave 8 editors. Timing uses a separate checkout at the same commit with only `git apply --unidiff-zero tools/cine_baseline.patch` applied from this wave. Build it with this wave's driver and copy its executables over disposable 0.8.0 extractions in Timing. The instrumentation adds scope recording, texture counters and export of already collected frames.

~~~powershell
python -B tools/cine_validate.py ../Baseline ../Review compare
python -B tools/cine_validate.py ../Timing ../Perf baseline
python -B tools/cine_validate.py ../Extracted ../Perf cinematic
python -B tools/cine_validate.py ../Extracted ../Review tour
python -B tools/cine_validate.py ../Extracted ../Review checks
./tools/validate_camera_collision.ps1 -Package ../Extracted/DX12 -Output ../CollisionDX -Launcher LaunchDX12
./tools/validate_camera_collision.ps1 -Package ../Extracted/Portable -Output ../CollisionCU -Launcher LaunchCUDA
python -B tools/cine_perf.py ../Perf
python -B tools/cine_review.py ../Review ../Delivery/Gallery
~~~

Performance runs use 210 frames without screenshots or the debug layer. The final histogram and optical passes are enabled on top of matched sunlight. Travel changes the eye for 120 frames and editing repeatedly opens and restores a roof. Inspect the raw CSV to distinguish graphics queue duration from CPU frame latency and overlapping CUDA work. The replay in ReplaySunShaft.cmd excavates a temporary room, samples the roof, opens it, places a 0.75 m shutter above the opening and reverses the edits. Camera cuts reset the meter. The fixed-camera entrance lighting change isolates gradual eye adaptation.

## Limits

Screen-space horizons lose offscreen geometry. Very long flights can outrun resident casters and show LOD seams, missing coverage or bright exterior pixels. Probe visibility is local and far-field skylight remains approximate. Removing both GI and shadows also removes the measurements needed to isolate an interior. Volume samples can resolve as dither or bands near thin blockers. The editor lamp is a short-range unshadowed aid. Optical transport is a ground-level approximation with one local fog sphere. The hardware measurements describe a single adapter. Future work could reuse a conservative coarse occluder independent of terrain draw residency and test a cached sky-view lookup at high resolutions.
