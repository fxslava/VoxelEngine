# Wave 15 · Distribution and vegetation

The private review workspace is C:/ISOLITH/Slots/S02. Open index.html there for the interactive comparison. The top right link opens the specimen collection with its baked atlases. Double-click LaunchMountain.cmd to start the mixed meadow. Close one editor before starting another. These launchers check the branch, editor, shader, height and map receipts and hold the shared adapter lease until the editor exits.

| Launcher | View |
| --- | --- |
| LaunchMountain | Mixed vegetation on Mountain |
| LaunchGrass | Wave 15 procedural blades at the same pose |
| LaunchBaseline | Verified Wave 14.2 DX12 editor at the same pose |
| LaunchInspector | Flowering grass in the Distribution Asset inspector |
| LaunchLOD | Green near meshes, orange middle, blue far and magenta billboards |
| LaunchPainted | Saved Mountain snapshot with edited density and tint |
| LaunchMountainCaves | Meadow flight starting point in MountainCaves |
| LaunchEntrance | MountainCaves at the excavation |

The first sample row, **Paint wildflowers**, has its own empty scalar mask. The background plants use the Mountain suitability map. The paintable row and nine mesh layers share one color field so an orange brush affects all nine species. Assign a separate field for a single species. The built-in Grass layer keeps its own controls. See the [brush guide](w15-paint.md) and [production notes](../Wave15Vegetation/README.md).

## Create a distribution

Import an OBJ as Static Mesh or open an isomesh. Select the embedded asset in Asset Manager and choose **Convert to Distribution**. The initial pivot is the ground centre of the referenced vertices. To keep an authored origin or import a prebuilt asset, use **New... → Distribution Asset from mesh or file...**. The file route reads a same-stem PNG and JSON when present. An embedded Static Mesh retains its own streams. Use **Albedo...** to attach the cutout if the embedded mesh has no texture.

Each of the three LODs accepts a file or a dropped embedded mesh. They share a local coordinate system and pivot. Missing lower levels reuse the previous mesh. Positions use metres and positive Y up. OBJ texture coordinates have a bottom-left origin. Each LOD can have one RGBA albedo texture up to 2048² and 100,000 triangles. RGB on OBJ position records is linear. The optional JSON sidecar supplies tint as an array of scalar weights, and color as an array of linear RGB triples, one element per position. Without tint the weight falls from one at ground level to zero at the top. Alpha cutout uses the albedo alpha. Faces render on both sides.

Double-click a distribution in Asset Manager. Preview the LOD at the desired orbit angle, adjust pivot, transform, tint influence, variation, surface alignment, seed and cutoff. Choose **Mesh only**, **Camera facing**, **Crossed cards** or **Multi-view atlas**. Click **Bake from LOD 0** after choosing the representation, resolution and number of uniformly spaced azimuths. Check the five channels using **Show baked atlas**. Save to publish the current mesh and bake to the library. Transform or alpha changes clear the stale bake. Export writes an independent .isodist. Importing an existing library ID from a file creates a new ID to avoid overwriting the original. Use Duplicate before editing the samples if you want to keep their initial settings.

The default library lives in assets/distributions under the runtime. These launchers use Wave15Vegetation/library under the lease. A scene stores references by distribution ID plus its own field and placement data. Keep the referenced library with a saved scene. The CBOR document carries settings, expanded triangle streams, source labels, textures and baked targets. Runtime snapshots are immutable. They are republished only when saved.

## Runtime and limits

The sampling grid retains 1,024 chunks of 256 candidate cells at the ordinary 0.24 m pitch. Density adjusts the admission threshold. Jitter, scale, rotation and the LOD lottery derive from stable cell coordinates and asset seed. Independent meshes share the toroidal window, terrain height input, surface probes, hierarchical depth and indirect command path. Visibility reconstructs transient mesh records each frame. It never rewrites the source mesh. The blade path caches its own geometry. Overlapping built-in Grass rows share a single admission lottery.

Density changes tag chunk bit 4, including the field interpolation halo and a terrain derivative cell. Color changes follow the tint path. The current CPU implementation rebuilds the bounded correction upload on a change and diffs page revisions for regional invalidation. The measured field cost includes the CPU packing and upload allocation. It excludes later shader work and display scanout. The mesh shaders process visibility on the GPU each frame. The render loop never waits for a new instance readback.

At most 16 active mesh rows use a shared 48-byte-per-candidate scratch buffer, 64 bytes of draw arguments and up to 64 MiB of unique uploaded model payload per generation. Field uploads have a separate 64 MiB limit. In-flight resources survive to their frame fences. The default blade pools remain 80.5 MiB. Per-asset layers can share geometry. Missing IDs and models that exceed the payload limit have no mesh draw.

The editor baker uses a hardware D3D11 offscreen device, two RGBA8 targets, float depth and a depth test. Only preview or baking stages data back to the editor. The DX12 runtime uses planar depth for the cutouts. The baked depth is stored for inspection. Atlas lookup uses nearest yaw and texel. The camera-facing cards rotate about the aligned up axis. The mesh LODs use the grass transition bands, followed by a stochastic transition to cards from 32 to 44.88 m at defaults. Thin foliage can shimmer and sparse silhouettes can visibly change across angles. The post-tonemap pass has no independent foliage shadows or temporal antialiasing.

The inherited generator requires the Mountain height seed, real mask and Full lighting. It handles visible excavation by checking projected roots against the current terrain. It does not seed stacked or subterranean surfaces. The source normal and height still anchor placement near silhouettes and offscreen. General terrain seeding, multi-material glTF conversion and parallax impostors are outside this implementation.

## Qualification

The baseline is d607406fbf477b97f6e9bcd9b010bec4fd5cb425. The baseline runtime is a private copy of the accepted executable, libraries and shaders verified against the workstation receipts. Both worktrees resolve inputs with Python 3.12 and tools/isolith_dev.py. tools/w15_inputs.py checks the accepted migration dependencies, scene outputs, scalar and color datasets, height seed and mapped paths. Source dependencies for the Release DX12 build were read from the matching Wave 14.2 handoff S03/deps. No historical binary is required by the new editor. The shared input map still references C:/VoxelEngine/out/w11/migration and the primary assets.

The tests use Intel UHD 630, Full lighting, integrated profile, preset 9, quality 2, EV 0, real masks, 512 MiB mesh budget and the existing P14b CoverageFirst settings. Runs are serialized with tools/isolith_slot.ps1 benchmark. tools/w15_run.py launches a fresh editor per case. Profiles and grass traces are enabled on both sides. Timed flights omit screenshots. The comparison checks the same scripts, executed camera positions and settings for 75 frames (36–110) at 960 × 540. The route pulls back 24 m and climbs 16 m before returning. Both scenes use the same outdoor coordinates. Additional captures inspect the cave entrance. Single runs are descriptive measurements on this adapter.

| Scene | Pass | GPU median / p95 ms | Scene GPU median ms | Frame rate | Patches | Mesh and card instances | Peak sampled DXGI MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mountain | 14.2 grass | 3.38 / 4.30 | 90.78 | 10.98 | 5,294 | 0 | 1,721 |
| Mountain | 15 grass | 3.46 / 4.39 | 91.38 | 10.89 | 5,294 | 0 | 1,722 |
| Mountain | 15 mixed | 7.25 / 9.51 | 96.07 | 10.34 | 5,294 | 1,682 | 1,754 |
| MountainCaves | 14.2 grass | 3.41 / 4.16 | 92.79 | 10.66 | 5,294 | 0 | 1,721 |
| MountainCaves | 15 grass | 3.53 / 4.30 | 94.02 | 10.51 | 5,294 | 0 | 1,721 |
| MountainCaves | 15 mixed | 7.49 / 9.37 | 98.90 | 9.96 | 5,294 | 1,683 | 1,753 |

Counts are median indirect submissions. The mixed sample adds 30.006 MiB of model buffers and scratch. Median Mountain mesh visibility took 2.62 ms. Mesh raster took 0.90 ms and billboard draws took 0.034 ms. MountainCaves billboard draws took 0.034 ms. The two flights reached 541 and 542 billboard submissions. The median absolute step in total mesh and card submissions was 25.5 and 26.5 respectively. This includes occlusion, thinning and camera motion. The gallery pairs the actual LOD diagnostic with the shaded view. A single cell is submitted to only one LOD. Aggregate counts alone cannot determine per-instance temporal stability.

On interactive Mountain with no screenshots the first field revision followed each press by one frame. Density, erase and color took 96, 81 and 80 ms to that sample, and 181, 151 and 153 ms to the first changed renderer return. The density and erase updates affected 2–6 chunks with median CPU field processing of 1.37 ms including history changes. Color affected zero density chunks with 1.05 ms median processing. Neither path reseeded candidates or regenerated cached blade geometry during the changed frames. Near mesh counts progressed through 387, 422, 394, 422, 394 and 422 for the unpainted, painted, erased, undo, redo and restored states. Tint changes retained 422. Saving to a new snapshot and opening it in a fresh process restored both fields, the orange strip and all ten mesh assignments.

On MountainCaves the same three presses registered after 101, 84 and 85 ms, with renderer returns at 175, 159 and 153 ms. Density and erase processing took 1.00 ms at the median, tint 0.95 ms. One geometry chunk changed during the density replay alongside an additional resident far patch. Color updates changed zero geometry or density chunks. The excavation replay reduced near mesh submissions from 417 at frame 50 to 374 at frame 110 and near blade patch submissions from 1,500 to 1,359. Vegetation cleared from the exposed cut, with a few thin stems visible around its edge.

The two build revisions used by the measurements are recorded per case in run.json. Mountain flight captures and timings used 6592c859. The later 6a8c3eb0 build added inspector controls and CPU field timing. The GPU shader paths are identical. The checked-in report script combines the two without altering the captures. The 14.2 and 15 grass comparisons deliberately keep the paint fixture disabled.

## Reproduction

Use an isolated slot with a baseline worker at the accepted revision. Prepare private native runtimes as described above, then run each group under the benchmark lock with builds paused. The names below correspond to fresh output directories. Import only into an empty demonstration library. The timing run saves a standalone scene and needs additional space.

~~~powershell
py -3.12 -B tools/w15_run.py import-visual 142-visual paint-visual meadow-lod
py -3.12 -B tools/w15_run.py 142-flight grass-flight meadow-flight
py -3.12 -B tools/w15_run.py paint-timed reload-visual inspect-visual
py -3.12 -B tools/w15_run.py meadow-caves-entrance-visual 142-caves-flight grass-caves-flight meadow-caves-flight meadow-caves-visual
py -3.12 -B tools/w15_run.py paint-caves-visual 142-caves-visual 142-caves-entrance-visual excavate-visual paint-caves-timed
~~~

After the measurements, run tools/w15_verify_bakes.py with NumPy and cbor2 to verify all 58 GPU views, then tools/w15_report.py to regenerate the private comparison and metrics. Run tools/w15_launch.ps1 -Prepare in the integration checkout to register the private launchers. The source files and visual evidence stay in the held workspace through acceptance.
