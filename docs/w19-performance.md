# Wave 19 qualification

## Results

A single buggy ran at a scheduled 120 Hz on the actual Mountain and MountainCaves scenes. The highest ordinary P95 tick cost in the comparison was 0.096 ms against the 2 ms target. The worst P95 complete runtime update was 0.626 ms per display frame. The private collision cache payload peaked at 14.84 MiB of the default 128 MiB. The active sweep waited at startup and when deliberately editing through the vehicle. No further guarded frames occurred in the unedited drives.

Environment was Windows x64, Ryzen 5 7500F, GeForce RTX 5070, Native DX12 Release, integrated profile, quality 2, 960 × 540 scene target, VSync off. Measurements use the editor's headless renderer, no captures or debug layer in timed cases. The harness advances 1/60 s per rendered frame independent of wall time. This exercises two fixed steps per frame. Results demonstrate processing headroom for one vehicle under these conditions. They do not measure a long interactive session at native desktop resolution.

| Run | CPU frame P50 / P95 / P99 ms | GPU graphics P95 ms | Present wait P95 ms | Median visual pages | Ticks | Horizontal displacement m |
| --- | --- | --- | --- | --- | --- | --- |
| Mountain Edit | 2.718 / 3.438 / 3.698 | 3.205 | 2.057 | 400 | 0 | – |
| Simulate parked | 2.739 / 3.521 / 3.886 | 3.282 | 1.457 | 400 | 798 | 0.67 |
| Play | 3.555 / 4.115 / 4.452 | 3.962 | 2.104 | 434 | 718 | 99.59 |
| High speed | 3.740 / 4.779 / 5.296 | 4.302 | 2.164 | 435 | 1,138 | 220.28 |
| Eject at tick 240 | 2.123 / 3.607 / 4.398 | 3.342 | 1.091 | 434 | 858 | 107.05 |
| Sculpt and drive | 3.429 / 4.105 / 4.425 | 3.856 | 2.199 | 433 | 862 | 53.17 |
| MountainCaves | 1.115 / 1.845 / 2.491 | 0.952 | 0.215 | 322 | 1,158 | 19.20 |

| Run | Jolt / car / combined P95 ms per tick | Runtime P95 ms per frame | Worker / queue P95 ms | Publish P95 ms | Peak MiB | Evictions |
| --- | --- | --- | --- | --- | --- | --- |
| Simulate parked | .0645 / .0040 / .0693 | .535 | 2.565 / 5.087 | .0089 | 10.30 | 7 |
| Play | .0743 / .0030 / .0770 | .585 | 1.953 / 1.912 | .0055 | 10.61 | 474 |
| High speed | .0923 / .0044 / .0958 | .626 | 1.802 / 2.077 | .0077 | 11.14 | 1,021 |
| Eject | .0805 / .0030 / .0837 | .528 | 2.490 / 2.880 | .0063 | 10.61 | 507 |
| Sculpt | .0739 / .0027 / .0765 | .574 | 1.831 / 1.934 | .0088 | 10.69 | 266 |
| MountainCaves | .0829 / .0023 / .0849 | .396 | 2.718 / 4.913 | .0059 | 14.84 | 63 |

CPU frame is the profiler Frame scope. GPU is the sum of completed depth-zero graphics queries, excluding overlapping async compute. Wait is the measured QPC present fence interval. These times overlap. Nearest-rank frame percentiles use the last 384-frame profiler window and skip at least 45 warm-up frames. Cold start is significant. For example Play frame zero took 9.425 s. For sculpt the retained profiler starts at frame 206. Over the whole sculpt run from frame 45, including the initial subtract, undo and redo, measured wall-frame intervals were 3.327 / 4.077 / 4.447 ms, maximum 12.846 ms. Restart at frame 244 took 6.120 ms of runtime work.

Tick costs use all executed ticks. Jolt includes its vehicle constraint and tire queries. Car covers controls, telemetry and body synchronization outside the solver. Combined uses each tick's sum. These are elapsed CPU-side intervals, not a per-thread cycle breakdown. Worker includes density, emission, private compute waits and mesh cooking. Worker and queue columns use per-frame means for completed jobs, publish covers insertion and replacement together per frame. Each excludes zero samples. At most eight jobs were outstanding. Byte counts exclude job scratch, world overhead and GPU memory.

## Checks and limitations

* On the same camera path Edit and parked Simulate matched all 360 paired visual residency counts, maximum delta zero. Counts change with chase and remote camera movement. In the ejection route scripted input continued driving while the camera moved 60 m up and 140 m back. It stayed independent of collision demand. The measured counts cannot prove identity of every visual page.
* Mountain reached 134.51 km/h on the long descent and finished with four contacts. A first pass found an all-degenerate page at an iso-level corner. The revised cook detects it, and the repeated high-speed run finished without an error. On the uneven spawn, settling and gradual creep totalled 0.67 m over 6.65 seconds with a final speed of 0.044 m/s. Use pause for a fixed inspection.
* The MountainCaves run started underground at Y −40.9 m and ended at −39.63 m with two wheel contacts, peak speed 14.52 km/h. This is a local passage test. The sharp rock limits straight travel. There is no claim of end-to-end cave navigation.
* Six authored operations succeeded. Tick 138 held through a paused subtraction, undo and redo. After resume the chassis descended from Y 14.83 to 13.50 m. Undo then put solid terrain through the car. Coverage correctly held steps. A nearby addition, recovery, a second cut and driving past the edited seam followed. There were 70 unready display frames including pause, recovery and initial preparation. The car finished with four contacts.
* A Mountain tape ran for 978 steps over 171.25 m. Replay peak position difference was 0.1547 m, peak orientation difference 0.6663°, peak velocity difference 0.204 m/s and 10 ticks had different wheel masks. An earlier build/run pair showed 0.0470 m peak position error. Replay is approximate. Use the fixed-tick file for comparisons because display poses can be one tick behind.
* The track covered acceleration and braking to rest, slalom, incline, downhill brake and reverse, transverse ridges, jump with airborne frames and four-contact landing. Reload stopped at tick 64. Four debug-layer Play cycles with a restart each produced eight starts and eight stops. Injected ImGui keys exercised driver controls, F9, F7, possession, restart, camera cycling and stop. These automated checks do not replace hands-on evaluation of mouse feel.
* NativeVoxelTests passed 558 tests in 76 suites. TerrainPhysicsTests passed 31 in five suites. Coverage includes stack sleep and impact, ramp descent, roof recovery, pause/step, rate independence, authored pose restoration, tunnel sweeps, page seams, missing coverage, stale work and edit replacement. GraphTests passed. MeshGpuTests and NativeDensityTest passed with the DX12 debug layer. A 36,000-tick flat steering run covered 1,488.75 m with two bodies. Process private usage was 52,359,168 bytes at both 30 and 300 simulated seconds. This does not establish a long-duration streaming memory bound beyond the explicit cache limits.
* In the native ridge/edge test ray, sphere and cylinder probes had peak suspension speeds 16.557, 10.440 and 7.489 m/s and unloaded samples 100/1324, 205/1416 and 302/1428 respectively. The 15 cm sphere reduced spikes while retaining more loaded samples than the cylinder. All three are selectable. Full throttle on flat ground reached 137.44 km/h in fourth gear after 20 s.
* Timed comparisons and the six track routes share the executable hash in the CSV. Debug, controls and exploratory captures can have other hashes. The packaging build refreshes revision metadata. See Reports/smoke.json for independent extracted-launch checks and Reports/evidence.zip for source traces, commands, binary hashes and regression logs. CUDA was outside the qualification matrix.
