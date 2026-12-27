# Wave 7 terrain collision evaluation

This work starts from local develop b3a13d6, including the virtual material persistence fix ade1479. It uses double-precision Jolt 5.5.0 as a private static dependency. Include its license in distributions.

## Camera and body coverage

In an interactive editor, terrain collision starts enabled for a fresh profile. Click the capsule beside the viewport view mode or press F6 to toggle it. Right-click the capsule to show or hide Terrain capsule. Its checkbox uses the same controller. Assign another shortcut under Editor Settings → Simulation → Terrain capsule. Explicit changes are saved in `%APPDATA%/ISOLITH/camera.json`, independently of scene files and keymap exports.

The green On indicator confirms local coverage. Wait means travel is guarded while collision pages load. N/A means coverage is unavailable. Hover for the reason and configured shortcut. If the camera starts in solid terrain or outside the grid, switch collision off, move into open space and turn it on again. Free flight on unsupported scenes preserves the request and collision resumes when a supported scene opens. Scripted headless playback still opts into contact using the environment controls below.

On a scene backed by an authored terrain journal, the controller constrains the flying camera. The eye is the centre of a vertical capsule with a 0.35 m radius and 0.55 m cylindrical half-height. Ordinary navigation remains available with F6 off. In the Terrain capsule window, uncheck Nested refinement for the L4 comparison, edit the four radii in metres, enable optional topology probes or drop a distant test sphere. The sphere uses continuous collision detection and gravity, with no default plane.

The planner measures minimum distance from each page box to any swept body box. Lookahead uses measured request-to-install latency with a 50 ms margin. The mountain grid starts at (-1000, -50, -1000) m. Each cell edge doubles per level and 32 cells span a page. Splitting a whole parent can extend fine coverage beyond a threshold.

| Level | Distance up to (m) | Cell pitch (m) | Page edge (m) |
| --- | ---: | ---: | ---: |
| L0 | 5 | 0.48828125 | 15.625 |
| L1 | 10 | 0.9765625 | 31.25 |
| L2 | 20 | 1.953125 | 62.5 |
| L3 | 40 | 3.90625 | 125 |
| L4 | 200 | 7.8125 | 250 |

The baseline uses L4 through 200 m. Both policies then double pitch whenever distance increases by sqrt(2), up to L10 and a default reach of 1600 m. The initial 5/10/25/50 m profile remains selectable with `ISOLITH_CONTACT_RADII=5,10,25,50`. In a 720-frame MountainCaves traversal and off-camera drop, tightening the outer rings reduced peak tracked payload from 14,173,595 to 13,701,944 bytes on each backend. Shortening the inner rings to 3/8 m gave no peak payload benefit on the short passage in the initial comparison.

The optional probe compares a coarse leaf within 100 m against the nearest child at the next finer level. It searches for lost vertical openings tall enough for the capsule and missing solid separators, using corresponding axial runs. A positive result requests a split. Six retained hints can add at most 42 leaves and are released beyond 125 m or on source invalidation. The test samples only one child and can miss oblique or thin features. Always use direct capsule tests to qualify a route.

## Execution and limits

- Physics owns its demand, meshes and residency independently of Vista, visibility and render buffers. Up to 32 sources include the camera, optional dynamic test sphere and active CUDA Play bodies. Legacy Play bodies contribute demand but remain in their own simulation. The capsule and sphere use the dedicated collision world on both backends.
- Two workers compose 33 cubed density samples from authoring data, including the positive halo. They emit Marching Cubes triangles on private CUDA streams or DX12 queues and cook Jolt meshes. Only workers wait for device readback. The editor publishes between queries, rechecking scene, ticket and footprint revision. Unknown coverage clamps motion. The camera sweeps and slides against installed meshes, checking coverage at L0 or L4 in baseline mode.
- Limits are 512 keys, eight outstanding tickets, four installation attempts per update, 96 MiB of installed shape and sample payload, and 98,304 emitted vertices per worker. Overflow fails a page and guards entry. The payload counter excludes allocator overhead, scratch, pending jobs and the 32 MiB Jolt temporary arena. Per worker, CUDA reserves 1,217,637 bytes each of device and pinned storage. DX12 requests 1,179,652 bytes each of output and readback and 35,944 bytes of upload before resource alignment.
- At 0.7.0 the evaluation covered terrain journals alone. At 0.7.1 it also covers live procedural geometry and sparse baked density layers on these journals. Legacy heightmap URIs and standalone frozen voxel entities remain outside F6 coverage. Mixed-level seam qualification, arbitrary edits under sleeping bodies and general Play simulation integration remain open.

## Reproduction

Build TerrainPhysicsTests and EditorApp with VOXEL_ENABLE_CUDA set to OFF and ON. Run TerrainPhysicsTests in each build. Use a private copy of MountainCaves revision 288 with its sidecars for the following fixed 60 Hz headless example. Substitute cuda for dx12 in the portable build.

```powershell
$env:ISOLITH_CONTACT = 'nested'  # baseline, nested or adaptive
$env:ISOLITH_CONTACT_SWEEP = '15.625,0,0'
./EditorApp.exe --backend dx12 --scene "$scene" --headless-size 800 450 --headless-camera -367.1875 -34.375 -93.75 --headless-pitch 0 --headless-pivot 8 --exit-after-frame 180
```

Check the [Contact] lines in logs/engine.log. The passage should reach (-351.5625, -34.375, -93.75) with zero blocks under nested refinement. Check the reverse sweep and a separate (0,10,0) roof request from the original start. The first blocked step should be roughly 5 m above the start. For the long passage, sweep (0,0,31.25) from (-304.6875, -42.1875, -171.875). ISOLITH_CONTACT_SPEED sets requested speed in metres per simulated second, default 15. This does not measure real-time throughput. ISOLITH_CONTACT_BODY=1 adds the remote drop. Run at least 720 frames and check contactSteps, velocity, displacement and bodyClamps together. The slope permits rolling.

meanMs measures worker service time per installed result, including uniform pages and optional probes. Queue time is excluded. peak is tracked installed payload in bytes. clamps include initial warmup. blocks count movement constrained by actual geometry. rejected counts obsolete tickets. failures and exhausted report producer or installation failures and demand pressure respectively.
