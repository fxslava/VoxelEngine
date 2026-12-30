# Wave 14.2 audit of lighting and viewport lifetime

Phase 1, areas E and F. Static review of the editor, shader, launcher, replay and device paths. No device run, build or implementation change in this review. A reported Intel UHD 630 hang on maximizing under full lighting remains **unattributed**. The strongest comparison gaps are different lighting defaults between launch paths, newly active grass and a resize replay that never asks Windows to maximize.

## Scope and history

These revisions are successive ancestors of the reviewed tree.

| Revision | Reference point |
| --- | --- |
| `1811b2ac165f9441aedfdb376f238d186f0ba8f1` | 0.12.2, earlier lighting and device work |
| `3ce4977e0395bf1458f3eecf74508088b53fd2a9` | Wave 13.1, geological baseline |
| `164b3e7ffcbbb11da03406f6a3e8cfda9f8af7d9` | Wave 14 |
| `00a3454773752b514cdc6d0b9c1ae2f37d7df77f` | Wave 14.1, all locations below refer to this tree |

The history and endpoint diffs show no replacement of the central deferred shader, standard passes, cinematic AO, meter, bloom, TAA, probe transport or terrain-lighting model between 13.1, 14 and 14.1. Compare `src/shaders/lighting.hlsl`, `src/renderer/passes/standardPasses.cpp`, `src/renderer/terrainLighting.h`, `src/renderer/probeTransport.h` and the cinematic shaders. The major changes affecting the resulting frame sit on either side of that code.

* Earlier work established look presets and persistence (`5f3939de`), HDR and postprocessing (`3c99dd92`), preview limits and integrated PCF (`206acc19`, `53817448`), editor frame fences (`8140ca68`) and presentation policy (`b7fff37b`). Preserve the waits, present flags and working shader paths when comparing revisions.
* Geological evaluation (`965d42a1`), independent pitch and diagnostics (`ffbb7653`), projected derivatives (`4ea0ec45`), stock defaults (`b0cd7193`) and P14b CoverageFirst (`c882d6b3`) precede 14.1. Exposed cuts route through geology (`96223e77`) and placed meshes receive inspection fill (`d3c9fda0`). The earlier demo launcher `tools/w14_launch.ps1` selects a different saved snapshot. It does not force `GEO_EVAL`.
* In 14.1, `dd7c8fba`, `9340b05e`, `f33481e6`, `ac051a46` and `7a5e5ede` change layer data, calibration, color page generation, invalidation, accounting and comparisons. Geological page generation blends covered volume or surface color upstream of deferred shading. Compare the same color mode, assignment contents, field revisions, fallback rate and settled camera. A difference in page albedo can survive unchanged lighting math.
* `ab429a30` connects distribution assignments and correction fields to grass and changes its automatic mode. `86d6e844` explicitly selects full lighting in the new launcher. `7a5e5ede` makes launcher generation reproducible. These changes expose extra full-frame work on stock scenes.
* `17bf7cc3` bounds feedback samples in clipped tiles and invalidates observations on viewport changes. `bdd44b7d` permits live resize during automatic exit. `17058f5b` records qualification. `e39d260d`, `9f346fc6` and `d89c0454` affect coverage, retained masks and reporting around edits. Keep the 14.1 bounds and invalidation fixes.
* `f8e0e6a0` and `8502cc28` add calibration, detached preview and comparison controls. `78d68176`, `6bbea486`, `2c3c9b47`, `330f1ba8`, `cd6dd304` and `b03d9850` concern editor tools and target selection. They do not redefine the illumination switch. Compare the actual docked viewport after panel changes.

Related evidence is in `docs/w141-architecture.md`, `docs/w141-interaction.md`, `docs/w141-residency.md`, `docs/w13-regression.md`, `docs/w131-regression.md`, `docs/wave8-lighting-guide.md`, `docs/cinematic-controls.md` and `docs/integrated-gpu.md`.

## E. Reproduce the two lighting paths

Use stock Mountain or MountainCaves with the same asset map, pose, authored settings, frame, color selection and panel layout. Every environment key below has the prefix `ISOLITH_`. The predicate in `src/material/contract.h:50` is `enabled && geology && (evaluation || view!=0)`. A material inspection view can therefore silently select the isolated pipeline.

| Setting | Simplified geological lighting | Full scene lighting |
| --- | --- | --- |
| `MATERIALS`, `GEO_ENABLE` | both 1 | both 1 |
| `MATERIAL_VIEW` | 0 | 0 |
| `GEO_EVAL` | 1 | 0 |
| `PROFILE`, `CAMERA_LIGHT`, `PRESET` | integrated, 1, 9 | integrated, 1, 9 |
| `VIEW`, `DIAGNOSTIC`, `RENDER_PERCENT` | 0, 0, 100 | 0, 0, 100 |
| `QUALITY` | absent for launcher parity | absent for launcher parity |

Verify the effective state after loading. `GEO_DIRECT` affects the workspace. `QUALITY` controls scene effects independently of the geological switch. Keep explicit High (`QUALITY=2`) as a separate comparison. Clear inherited overrides or log every one. Keep camera light at 1 for parity even where isolated terrain ignores it.

**Native and launcher defaults.** `src/editor/editorScene.cpp:909–924` and `src/editor/materialRecipe.h:96–108,135,154–182,223–235` recognize specific stock sample identities and data. A recognized sample without an overriding authored setup defaults to enabled granite geology, evaluation on, tiling 8, 20 octaves, refinement 3 and 0.5 texel per pixel. Authored recipes persist evaluation and material view. Environment values override them on load. A renamed or saved scene may differ. Stock migration supplies a Grass assignment and a disabled Surface color assignment when their source prerequisites hold. Check the loaded rows.

`tools/w141_launch.ps1:36–76` sets integrated profile, DRED, direct workspace, **evaluation off**, requested color match (default geology), camera light on, mesh budget 512 MiB and allocator 2. Other environment settings can leak in. Its verification uses 75 frames at fixed 1024 × 576 and checks a grass chunks log on the mountain samples. That check does not establish visible blades, normal blade color or maximize behavior.

**Preview limits.** See `src/editor/editorApp.cpp:535–610`, `src/editor/editorRenderer.cpp:79` and the per-frame lighting copy. The stock look uses preset 9 and EV 0. Fill can come from saved preferences. On integrated hardware, leaving quality unset can cap the frame even with High selected. Any explicit quality, including 0, removes the automatic preview limit. Check overrides such as `GI_GRID`, `PROBE_MIB` and `BLOOM_DIVISOR`.

| Typical settings | Integrated preview | Explicit High |
| --- | --- | --- |
| Cascades, resolution, filter | up to 2 × 512, hard | 4 × 2048, quality filter |
| GI grid, probe budget, updates | 128, 4 MiB, up to 32 | 256, 16 MiB, 128 |
| Volume steps | 6 | 16 |
| Half-resolution AO | 1 × 2 | 3 × 4 |
| Bloom levels, divisor | 3, 2 | 5, 1 |

### Composition and appearance

Follow `src/renderer/passes/hybridPipeline.h`, `standardPasses.cpp`, `src/material/geoStream.inl`, `src/shaders/lighting.hlsl` and `w6Lighting.hlsli`. Mesh and voxel geometry populate the G-buffer, with the terrain capture path conditional on lighting. PageID feedback drives material residency. Lighting binds the generated material, schedules AO as applicable, integrates probes and shades into HDR. Metering, bloom, guides and transparent work, TAA and tonemapping follow as enabled. Native masks, color map and grass are gated by the full path. Field overlays remain possible in either path before the scene texture reaches ImGui.

Both modes use the geological screen footprint, selected page or fallback, decoded color and relief. Stored color encoding must be accounted for before linear shading. Terrain uses marker 2 with optional LOD metadata. Caps use 1.25 and meshes use 1. There is no second fullscreen geological tint in this route.

* **Simplified.** The evaluation branch uses a studio background and `geoLight` with nominal azimuth −44°, elevation 37°, warm Lambert key, cool ambient weighted by baked AO, adjustable direct AO and a small Blinn highlight (exponent 22, scale 0.04). `w6Diagnostic` maps the bounded display result back through inverse ACES for the common gain-1 ACES and gamma 2.2 output. The terrain branch bypasses scene lights, lamp, GI, shadow capture, screen AO, meter, temporal resolve and grass. Baked AO still affects the rock. Diagnostic material views can also take this short path.
* **Full.** Geological material enters GGX shading at roughness 0.73 with zero metal, coat and emissive. Scene lights and inspection fill, cascade visibility, probe lighting, sky and AO, atmosphere, fog and scattering contribute according to the active settings. Metering runs for automatic exposure or histogram use. Bloom and temporal AA depend on cinematic settings. The final exposure and tone curve can change perceived color independently of albedo.

### Confirmed behavior and restoration candidates

1. **14.1 diagnostic grass leak.** `ab429a30` changes the automatic grass default from 0 to 4 for contributing assignments. `src/renderer/passes/grassPass.h` and `src/shaders/grass.hlsl:137` show the interaction. Mode 4 from `23f098f8` replaces normal shaded colors with green, orange and blue LOD bands. This can look like incorrect full lighting. Isolate with explicit `GRASS_MODE=0`. For real shaded blades set **both** `GRASS_MODE=3` and `GRASS_REAL=1`, since an explicit mode can otherwise default to synthetic input. Preserve density and correction fields, use the shaded real path automatically and reserve mode 4 for requested diagnostics. Validate row disable and zero weight without forcing a mode, since explicit modes can bypass automatic activation.
2. **Pre-existing cascade indexing.** `src/shaders/atmosphere.hlsli::shaftVisibility` (`5a374dc8`) counts all four split distances. `TerrainLighting::capture` initializes unused splits to zero. Positive depths already count two inactive splits under a two-cascade preview, causing the out-of-range path to return zero. Three cascades are also biased. Match direct sun visibility by counting active splits only and test 1–4 cascades. This affects shafts and does not establish a device fault.
3. **Pre-existing odd extents.** `src/shaders/cineAO.hlsl:15–21` (`a354a7bf`) reads all four child depths even where a last row or column is missing. Texture loads outside the texture yield zero, which the positive-depth logic rejects. Explicitly guard missing children while retaining reduction weights. Do not infer a GPU hang from these reads.
4. **Comparison and UI hazards.** Geometry and indirect voxel passes can still apply `terrainJitter` under global TAA while the temporal pass is gated off in isolated or diagnostic frames. Match phase or disable jitter consistently for comparisons. Capture statistics can remain stale across isolated frames. The Lighting panel warns about material views without explaining all evaluation overrides. Show the effective lighting mode, preview cap and active diagnostics, and identify statistics that were skipped.
5. **Restore deliberately.** The earlier stock sample default remains available through `GEO_EVAL=1`. Reverting the central deferred shader would not address the launcher override or grass mode. Keep authored scene choices, make launcher intent visible and compare matched output before choosing which default to expose.

### Editor state that affects interpretation

* Window → Virtual Materials → Isolate lighting (`src/editor/editorUI.cpp:1071`) changes the material recipe. Window → Lighting → Limit preview changes the frame cap. Selecting an explicit quality clears that cap. Disabling Lighting selects lighting view 1 on the frame copy. Isolated terrain returns earlier, so mesh and terrain responses can disagree.
* The viewport Lit choice clears field visualization. Material view, lighting diagnostics, chunk visualizations and grass modes are separate. Lighting → Final clears lighting and cinematic views but leaves material state alone. Scene lighting JSON persists the lighting view, omits the cinematic diagnostic and keeps camera-light preferences separate.
* The relative runtime `editorLayoutDx12.ini` contains dock nodes and `[Isolith][Workspace]` with 20 panel flags including Lighting and Virtual Materials, plus workspace preferences. Different private APPDATA directories in the 14.1 launcher still share the runtime layout, including verification. Preserve the user's ini. Record an independent copy per test and report the actual scene rectangle. Replay or the **presence** of `ISOLITH_GEO_RESIZE_TEST` (even 0) redirects ImGui to `ISOLITH_REPLAY_LAYOUT` or no ini. Automatic exit alone does not. Reset Layout reconstructs docking and panel flags while preserving lighting choices.

## F. Resize, resource state and GPU lifetime

### Two extents and two synchronization points

1. `src/core/window.cpp:124–151` handles a non-minimized `WM_SIZE`, including Windows maximize. Interactive border sizing can coalesce until `WM_EXITSIZEMOVE`. Minimization skips normal rendering. F11 changes window style and follows a different path.
2. `EditorRenderer::resize` checks the extent, drains the direct queue and checks removal. The device resize path drains again, releases external back buffers and RTVs, calls `ResizeBuffers` with present flags preserved and reacquires buffers and current index. The synchronous work runs from the window callback. A stalled queue can block message processing there. A thrown failure crossing the callback is also a diagnostic risk.
3. ImGui supplies a second extent from available dock content. Truncation, side panels, DPI and render percentage (50–100) affect the actual scene dimensions. Tiny or hidden views can leave the prior target rendering. The frame currently using the old scene SRV must finish before the view is destroyed.
4. `src/editor/editorApp.cpp:2302–2426` applies a changed nonzero requested scene extent after present. `resizeSceneTarget` checks 1–16384, drains the queue, checks removal, invalidates feedback, clears graph state, destroys old scene views, retires free transients and creates D32 depth and RGBA8 scene color with a pixel-readable handoff. Failure during recreation lacks a full rollback to the old scene. Log window, pending dock, applied scene and swap-chain dimensions separately.
5. The editor signals the direct queue after Present and waits for the newly acquired swap-chain slot before recycling that slot's allocator, 1 MiB upload storage, shader-visible descriptor range and readbacks. `rhi::d3d12CommandQueue` uses a synchronous `SetEventOnCompletion` with a null event. Treat a completed fence of `UINT64_MAX` as removal. A flush can return after removal, so check the device explicitly. No use-after-free was established by this inspection.

### Resource and dispatch inventory

`src/renderer/graph/renderGraph.cpp:123–294` resolves declared textures before execution. Track graph transitions between render/depth, UAV, pixel SRV and non-pixel SRV states, with UAV barriers for repeated unordered access. Several producer/consumer pairs use manual transitions outside this graph. Preserve single-queue ordering if returning pooled handles on graph clear before submission. `rtManager.endFrame()` retires after submit, and free transients can survive two idle frames. `retireAllTransients` can signal new fences after a flush. Nonblocking retirement permits old and new allocations to overlap. Persistent histories resize on use, so a disabled path can retain its previous allocation.

| Resources | Extent, ownership and boundary review |
| --- | --- |
| Swap chain and ImGui | Window-sized back buffers, per-buffer RTVs, present ↔ render target transitions. Scene color is a separate dock-sized SRV sampled by ImGui. Keep descriptors live through submission and fence completion. |
| Scene, depth and G-buffer | Scene RGBA8, D32, three RGBA8 channels, float4 world position, velocity and RGBA16F HDR track scene extent. Raster viewport and scissor follow the current target. Pixel-readable output is restored for UI. |
| TAA | Two persistent RGBA16F histories, ping-pong names, reset on dimension changes and guarded dispatch. Validate history after isolate/full toggles with and without a size change. |
| Cinematic AO | R32 depth levels 0–3, half-size R16 horizon and full R16 resolve. Rounded-up dispatches guard writes. Child loads at odd edges need the explicit check above. Horizon level selection and bilateral reads have bounds handling. |
| Meter and bloom | Fixed 32 × 18 metering tiles, 64 bins and 65 × 1 alternating histories with reset and inter-dispatch synchronization. Bloom uses reduced RGBA16F down and up chains and a combined target. Check the last output lane at each level, including dimensions smaller than a group. |
| Shadows and probe transport | Atlas size and grid follow quality, independent of dock size. Replacements retain previous slot references. Grid, lookup, atlas, per-slot update jobs, tables, queries and readback use their own bounds and transitions. Check active cascade count independently of texture legality. |
| PageID and geology | `17bf7cc3` clips Halton samples to valid pixels in the final 8 × 8 tile. Resize discards stale observations. The 8192-entry hash, 4096 unique limit and 32 probes can lose requests under pressure. Dedup supports two dispatch axes beyond 65535 groups. Compact footprints use side 1, 2, 4 or 8, four words per sample and checked size arithmetic. All participating lanes reach required barriers. `geoStream.inl` synchronizes argument generation and indirect work and exposes the pool and table to graphics and compute. Publication is bounded. Monitor misses separately from invalid accesses. |
| Grass | Full-only. Committed hierarchical depth storage grows with the view and retains references by frame slot. Two slot depth targets have DSVs. Fused 8/4/2/1 reductions keep partial lanes participating in barriers, clamp depth fetches, guard writes and insert UAV barriers with explicit state changes including COMMON. No missing group barrier found here. Retained capacity can keep a maximize peak resident after restore. |
| Material calibration and overlays | Preview textures use fixed 96, 192 or 272 × 168 variants. A larger ImGui image does not imply a matching GPU reallocation. Check the expanded CPU/HLSL parameter layout when changing bake fields. Full-path native masks, color and grass run after tone mapping. Field overlays remain independent. |

**Illustrative allocation floor.** The G-buffer alone is about 32 bytes per scene pixel. With scene color, depth and HDR the total reaches 48. Two temporal histories add 16, four AO depth levels plus horizon and resolve about 7.8, a three-level half-size bloom chain about 3.3, and a grass depth pyramid with two depth slots about 13.3. Together that is about **88 bytes per pixel, or 175 MiB at 1920 × 1080** if all are resident at those sizes. This arithmetic excludes row or heap alignment, swap-chain buffers, other pooled or retired resources, uploads, captures, terrain, material feedback, atlas, probes and driver allocations. It is not a measured budget. Actual dock dimensions and active options matter. Buffer allocation headroom checks of 256 MiB do not cover every texture or committed grass allocation. Thirty-frame summaries can miss a resize peak.

### Removal evidence and unresolved risks

* `src/dxcompute/main.cpp:168–228` configures DRED before normal device creation in `src/rhi/device/graphicsDevice.cpp:64`. Enable `ISOLITH_DRED=1` or `--dred` at process start. `--debug-layer` is an additional diagnostic run. `src/editor/main.cpp:501–559` collects removal information on the failure path after the editor loop. Preserve logs before the next start. A blocked callback, abrupt process loss or hard GPU hang may never reach the collector. PIX event coverage depends on `USE_PROFILING` and many internal operations lack individual labels.
* Earlier `docs/w13-regression.md` and `docs/w131-regression.md` describe cold-start HUNG cases with limited DRED evidence. The 13.1 report names intermediate build 3c18de9f (unavailable as a local revision) and records a cold streaming fault after 3 of 25 operations, before the next density dispatch, without a matching live or freed allocation. `d5748abd` improves native DRED activation and breadcrumbs. `d3a7761a` addresses density SRV/UAV bounds. Those incidents are useful context and do not identify the failing operation in a Windows maximize.
* Potential causes to distinguish are GPU workload and allocation overlap under full lighting, a stall in one of the synchronous waits, a removal surfaced later than its triggering submission, and state or descriptor mistakes in a conditional pass. The source review provides no device-side evidence ranking these causes. Before changing synchronization, log begin/end of each wait, submitted and completed fence values, HRESULT, removal reason, frame slot, pass, dimensions, resource creation and memory budget. Consider coalescing resize requests outside the window callback and using bounded diagnostic waits while retaining the fence requirement for reuse. Never reuse an allocator or descriptor after a timeout alone.

### Qualification gap and proposed phase 2

`tools/w141_resize.py` and `tools/w9_run.py` exercise scripted window sizes, minimize/restore, splitter movement and repeated target changes over 125 frames. The harness forces High and normally leaves `GEO_EVAL` unspecified. A stock Mountain load can therefore be simplified. The replay does not assert the effective lighting mode or request a genuine Windows maximize. Its success cannot certify the reported sequence.

1. Begin with the exact stock launcher environment in an isolated runtime and capture the effective recipe, graphics profile, preview state, diagnostics, grass mode and real flag, monitor work area, DPI, camera, layout, driver, device, memory budget and build revision. Preserve a matching initial layout for each run. Run device work serially under the session adapter lock.
2. Request Windows maximize and restore through the normal system command or `ShowWindow(SW_MAXIMIZE)`. Verify `IsZoomed`, client extent, applied scene extent and completed post-resize presents. Track the first frame after the change and a settled sequence. Include cold and warmed streaming separately.
3. Compare automatic full, full with grass disabled, full with real shaded grass and true simplified at the same camera and render percentage. Then compare explicit High separately. Keep the requested resolution. Do not mask failures with a smaller viewport or a longer OS device timeout.
4. Repeat with clean and persisted layouts, odd and even target sizes around 8/16/32-pixel boundaries, repeated restore, splitter movement and minimize/restore. Record differences in peak allocations, delayed retirement, descriptor usage, feedback age, history validity and the last completed submission. A debug-layer run can identify validation errors but adds overhead.
5. On failure retain the last log, DRED auto-breadcrumbs, fault VA and allocation lists, removal HRESULT, elapsed waits and last successful screenshot. Report a timeout, a device removal and a presentation failure separately. Require real post-resize image and frame progress before declaring success.
