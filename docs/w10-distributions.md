# Mountain GPU distributions · DX12 evaluation

Start from the isolated distribution integration checkout. Build EditorApp in Release with the workspace resolver and pinned FetchContent sources, as for Wave 9. Use the same Python environment as the mask converter. The following commands assume a fresh migration output. Reuse an existing verified migration by skipping the first command. Resolve the map again after any input or revision change. The map step always follows the shared resolver.

~~~powershell
python -B tools/voxel_masks.py --output out/migrated --reference
python -B tools/w9_map.py out/migrated
python -B tools/w10_surface.py
python -B tools/w10_flight.py out/dev/src/editor/valley --valley
./tools/LaunchMountainGrass.cmd
./tools/LaunchMountainGrassFlight.cmd
~~~

Both launchers use Cinematic Landscape, quality 2, EV 0 and camera light 1. The first opens about 1.66 m above the Mountain source surface. The second runs a scripted valley traverse, return and repeat. These are development launchers with a private runtime. The Wave 9 review archives contain no grass code. The optional pass is off in ordinary launches. The DX12 preview targets the Mountain source transform, including MountainCaves. CUDA continues to use the previous terrain renderer.

## Controls

Set these environment variables before launching. The renderer reads them at initialization. The first two defaults in the table apply to the supplied launchers.

| ISOLITH_GRASS_ suffix | Default | Meaning |
| --- | --- | --- |
| MODE | 3 | 0 off, 1 roots, 2 quaternion up vectors, 3 blades, 4 LOD, 5 slots |
| REAL | 1 | 1 requires channel zero of an attached mask. 0 intentionally uses a constant weight of 1 for Mountain diagnostics |
| RADIUS | 0.172 | Horizontal radius in metres, range 0.03 to 0.23 |
| BLADES0 / BLADES1 / BLADES2 | 24 / 8 / 3 | One to 30, 10 or 3 respectively |
| LEGACY_TINT | 0 | Set to 1 to reproduce the Wave 10 GBuffer tint with TINT, FALLOFF and DARKNESS |
| REFINEMENT | unset | Override the editor's resident material blend from 0 to 1. Its default is 0.35 |
| TINT | 0.98 | Legacy root albedo influence from 0 to 1 |
| FALLOFF | 2.4 | Exponent from 0.1 to 8. Increasing this extends terrain influence up the stem |
| DARKNESS | 0.36 | Intrinsic linear light reduction from 0 to 1 |
| TRACE | unset | Optional GPU readback CSV path |

## Spatial ownership and visibility

One draw instance represents a patch. Signed world lattice cells at 0.24 m pitch produce a stable jittered center, identity, float3 position and xyzw quaternion. A 256 × 256 block has 16 × 16 chunks. Each chunk has 256 patches in a 16 × 16 lattice. The default 32 × 32 toroidal window holds 262,144 candidates (12 MiB) independently of visibility. The CPU only replaces entering coordinates or dirties regional dependencies. Frame-lagged votes carry the original coordinate tag. Stale tags cannot claim a recycled slot.

The direct queue builds a full max-depth pyramid from the current world-position buffer. A 1.15 m conservative patch sphere covers the maximum root offset and oriented blade. The projected interval picks a mip covering at most two cells per axis. Four loads compare against the nearest possible patch depth. Empty pixels cannot occlude. Lattice Bayer ranks crossfade 10–14 and 24–32 m. An independent rank permutation thins from 28 to 60 m. Three visibility bitsets drive compact reference lists and three ExecuteIndirect draws. Point and line diagnostics visualize compacted references. Visibility uses no proxy rasterization.

Each pool retains visible winners and reuses the least recently seen unpinned slot under pressure. Generation writes only dirty slots. Geometry visibility demand arrives after the frame fence, so new demand may wait several frames for a slot. The trace counts demand without a ready slot separately. Compaction never relocates cached geometry. A separate D32 surface provides blade depth ordering. Terrain depth comes from the same world data as visibility.

| LOD | Slots | Blades | Vertices per blade | Bytes per slot | Pool MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 64 | 24 | 7 | 688,128 | 42 |
| 1 | 160 | 8 | 5 | 163,840 | 25 |
| 2 | 384 | 3 | 3 | 36,864 | 13.5 |

A 16-byte vertex carries half-precision offsets relative to the blade root, a horizontal root offset and linear vertex color with height. A deterministic jittered sequence spreads the nested blade sets over the patch disk. Shorter prefixes widen their silhouettes. Each blade has independent shape, bend, taper, orientation and color. An immutable 16-bit index template per LOD reuses these vertices across 5/3/1 triangles per blade. The pools reserve 80.5 MiB by default or 97.25 MiB at 30/10/3. Other logical allocations include the 64.03 MiB upload height seed, 3 MiB compact indices, 96 KiB bitsets, 16 KiB votes and the resolution-dependent pyramid and per-frame depth surfaces. These figures exclude D3D allocation alignment and driver allocations.

## Terrain coupling and limitations

World placement starts from a private 4097² float height seed matching the imported L0 surface. A projected vertical search refines visible centers. The vertex shader intersects each root with the local terrain tangent and uses neighboring current terrain pixels for changes in slope. The green mask controls patch acceptance only. The separate [voxel colormap](w101-colormap-inspection.md) provides unlit linear albedo per root, including roots beyond the viewport. The scene supplies the fallback for absent coverage. Already resident, current [virtual terrain material](w10-terrain.md) can refine this baseline without submitting additional terrain requests. Revision changes including preview withdrawal, undo and redo dirty affected XZ columns and cached copies at every LOD. The original seed and masks stay stationary. Visible patches cache a 5-bit square-root code per color channel plus a validity bit in the spare half of the vertex Z word. The first draw samples its roots. Later refreshes update that word without rebuilding blade shapes. A source, material or refinement change invalidates the corresponding tint revision. Unavailable pages leave a pending stamp until publication. Valid cached samples move by at most one code per channel per refresh.

Edit → Editor Settings → Graphics → Grass material controls terrain tint, tint exponent, grass color, brightness, tip color influence and material refinement. At full tint the intrinsic contribution is 0.6 times the fourth power of normalized height. It reaches 3.75% at half height. Color and brightness are in linear light before the grass pass's display transform.

This is a height-surface preview. It does not seed arbitrary caves or stacked surfaces. At silhouettes and offscreen edges the renderer has limited depth evidence. It rejects ambiguous visible roots and uses a tangent estimate for roots just outside the image. A vertical difference over 0.38 m inside one patch can suppress a blade. The post-tonemap pass uses direct color and a canopy shading approximation. Thin edges can alias. Grass does not yet participate in scene TAA or shadow rendering.

## Reproduction and profiling

Run the oracle under the slot build lock, and editor runs under the benchmark lock with builds paused. Omit captures and traces for timing. The optional --no-feedback comparison uses the editor's existing Vista-only demand path. Inspect the demand log to verify actual behavior. Never use that switch for acceptance by default.

~~~powershell
./tools/w10_oracle.ps1
python -B tools/w10_flight.py out/climb
$env:ISOLITH_GRASS_MODE='3'
$env:ISOLITH_GRASS_REAL='1'
python -B tools/w9_run.py out/rays --script out/climb/rays.json --pose -105.47 39 9 .65 12 --frames 175
python -B tools/w9_run.py out/first --script out/climb/outbound.json --pose -105.47 39 9 .65 12 --frames 165
python -B tools/w9_run.py out/repeat --script out/climb/path.json --pose -105.47 39 9 .65 12 --frames 393
python -B tools/w9_run.py out/visual --script out/dev/src/editor/valley/path.json --pose -105.47 39 9 .46 12 --frames 393 --trace --shots
python -B tools/w10_trace.py out/visual/Mountain/grass.csv --require-draw --output out/analysis --profile out/visual/Mountain/profile.csv.frames.csv
~~~

The profiler retains 120 frames. Compare the same 109 forward positions at frames 52–160 and 280–388, with the reverse leg filling residency before the repeat. Cold means a new process and terrain cache. The OS disk cache is untouched. The route generator bounds every swept segment using the surrounding L0 samples expanded by 1 m horizontally. Verify the generated rays separately against the engine. These routes target unmodified Mountain. They do not provide interactive collision handling after edits.
## Residency, range and density

Controls use the same ISOLITH_GRASS_ prefix and are read once when the pass starts. LaunchMountainGrassDense.cmd uses the real map, 1,048,576 resident patches, 68.3377778 patches/m² at 60 m, and 90/63/13.5 MiB. The ordinary launcher retains the 262,144-patch preset. The camera window bounds actual coverage. At fixed density, increasing distance alone cannot supply extra patches outside that window.

| Suffix | Ordinary value | Interpretation |
| --- | ---: | --- |
| MAX_PATCHES | 262144 | 256 to 1048576. Round down to a whole 256-patch chunk |
| DENSITY | 17.361111 | 0.01 to 400 candidate patches per square metre. Center spacing equals the inverse square root |
| LOD0 / LOD1 | 14 / 32 | Upper ends in metres of the near and middle transitions. Start at 5/7 and 3/4 of each end, with no transition overlap |
| DISTANCE | 60 | Outer end of LOD2 in metres. The range is 1 to 1000 |
| THIN_START | 28 at 60 m | Thinning begins here in metres. By default this is 28/60 of DISTANCE |
| THIN_POWER | 1 | Exponent on one minus the smoothstep, range 0.05 to 10 |
| THIN_FLOOR | 0 | Surviving fraction immediately before the cutoff, 0 to 1 |
| POOL_MIB0 / POOL_MIB1 / POOL_MIB2 | 90 / 45 / 13.5 | Legacy MiB budgets converted to complete slots using 15/9/3 references per blade. Indexing preserves slot counts. Each must fit one chunk. At most 1024 MiB per pool |

The ordinary pool defaults correspond to 64/160/384 slots at the default blade counts. Smaller windows reduce the default slot counts proportionally. At 64K, 16/40/96 slots use 20.125 MiB. Growing to 512K or 1M above the ordinary window adds no automatic geometry capacity. Explicit pool sizes can be set independently. A 512K window has 44 complete rows of 46 chunks and a partial row. The wrapped hash preserves the physical addresses of overlapping chunks.

## Presentation

Edit → Editor Settings → Graphics → VSync switches live and saves to %APPDATA%/ISOLITH/graphics.json. Development launches default to off. The grass launchers isolate their profile under out/dev/src/editor/private. The portable Wave 9 launchers request off at each startup. ISOLITH_VSYNC=0 or 1 overrides startup only. Scripted runs ignore interactive settings. ISOLITH_TEARING=0 is a diagnostic opt-out. The device logs the actual Present arguments and DXGI support at startup, resize and live changes. On a tearing-capable windowed device, interval 0 with flags 0x200 is the uncapped path. Interval 1 uses no tearing flag. The renderer still synchronizes back-buffer ownership on fences. Neither the boot wait nor the minimized-window wait limits an active flight. External compositor or driver policy can still affect delivery.

## Scale study

~~~powershell
python -B tools/w10_scale.py out/study
python -B tools/w10_scale.py out/study --shots
python -B tools/w10_scale.py out/controls --controls
python -B tools/w10_flight_report.py out/paired --run
~~~

The survey pose is (-105.47,50,-2) with pitch 0.42 and pivot 22. Screenshots run separately at eye and ridge poses. Use fresh output directories for new builds. The study fits a circular range inside each window by selecting the lattice pitch for that window and distance. This trades density against reach. The fixed-density controls hold four candidates per square metre at 1M while sweeping distance. The synthetic source removes vegetation weighting only. It still uses the Mountain surface tests and HiZ.

The CSV reports median resident and submitted work from frame 60, in addition to the GPU median and p95 of the retained profiler frames. Visible includes demand for unavailable slots. Rendered patches, blades and triangles count indirect submissions before vertex clipping or pixel depth rejection. DXGI local usage is sampled process-wide, including the terrain renderer. Geometry MiB is the logical allocation before heap alignment. At 64K the pool defaults shrink to 16, 40 and 96 slots (20.125 MiB total). At 256K and above the defaults stay fixed. The paired routes bracket the two grass modes with two controls. The 1M flight uses 64 candidates/m² at 60 m and standard budgets. Run w10_flight_report.py against the paired flight output to restrict timing to the identical forward legs and check every camera command.
