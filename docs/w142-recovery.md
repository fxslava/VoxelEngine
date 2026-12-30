# ISOLITH Wave 14.2 recovery

[Audit](w142-audit.md) · [Baseline findings](w142-findings.md) · [Flight and presentation protocol](w142-comparison.md) · [Lighting and resize](w142-lighting-audit.md) · [Materials](w142-material-audit.md) · [Selection and input](w142-field-audit.md)

## Manual evaluation

Use the LaunchMountain scripts at the root of S03. Each launcher checks the integration branch, input manifest, HEAD and executable SHA-256 against reports/release.json. It runs the native DX12 Release editor under the shared adapter lock. Close one editor before starting another. The per-launch receipt under reports/launch-<time> records the actual executable, hash, options, environment and revision. The editor saves its own profile in the private runtime. Evaluation uses the Mountain source assets by verified map. There is no dependency on another slot or a historical Handoff for building or launching the editor.

| Launcher | Starting view |
| --- | --- |
| LaunchMountainSimple.cmd | Mountain with lightweight geological lighting. Recommended for sculpting on Intel UHD 630. |
| LaunchMountainFull.cmd | Mountain with scene lighting, shadows and post-processing at the integrated profile's preview quality. |
| LaunchMountainGrass.cmd | Full lighting at ground level with the automatic production distribution. |
| LaunchMountainCombined.cmd | Ground level with terrain-local palette calibration and the surface correction. |
| LaunchMountainCaves.cmd | Full lighting at the cave entrance. |
| LaunchMountain.cmd | Mountain using the last saved lighting preference or, on a fresh profile, the scene default. |

Choose **Lighting → Simplified** or **Lighting → Full** in the main menu. The same choice appears in the Lighting panel and graphics controls. A menu choice takes effect immediately and saves simplifiedLighting in graphics.json alongside VSync. A named launcher supplies the initial mode for that session. It does not write a preference on startup. A material diagnostic takes precedence until Shaded is selected again. Simplified uses the established isolated geological renderer with material normals and baked ambient occlusion. It skips full-scene grass, shadows and temporal composition. Scenes without procedural geology use Full.

## Authoring

S, W, E and R select, move, rotate and scale. B toggles sculpt. P toggles the last chosen paint tool. The three paint icons next to sculpt share the brush manager, alpha mapping, world-space radius adjustment, sampling, capture, interpolation and transaction handling. One writer owns a stroke. F, Shift+F and Ctrl+F adjust radius, strength and hardness. Brackets or Ctrl+wheel step the radius. Selecting a field or linked layer alone does not force the viewport out of Lit. Changing tools preserves the prior viewport mode until leaving paint. Cross Section and Isolation Box are independent.

* **Voxel Mask Brush** displays its active mask over the visible terrain. Change the target in Paint Brushes or select a different mask to follow it immediately. This tool writes the mask directly. An empty field displays its default. Hidden and locked targets must be made editable before painting. Advanced diagnostics are optional.
* **Terrain Layer Brush** shows the geological result in Lit. Use a geological assignment with an enabled layer, positive weight and visible editable mask. Resolve a shared assignment in Terrain Layers. The layer channel controls the edited value. **Normalize geological weights** applies the existing atomic redistribution across eligible geological channels. Color and distribution fields stay independent.
* **Colorize Brush** shows albedo in Lit. Choose an editable color assignment, use **Use selected color field**, or choose **Create paint layer** for transparent coverage. Set linear RGB and coverage and use Replace or Erase. Erasing removes coverage and reveals underlying albedo. The color and scalar values are stored separately. Undo and redo strokes through the existing field history. Empty layer creation has explicit undo and redo controls in the paint panel.

Grass tint is available under the built-in Grass distribution's **Grass tint** section in Details. It edits the shared runtime controls. View grass in Full lighting. An unassigned distribution uses Mountain suitability channel zero. Removing an assigned mask clears its inversion. Mode 3 uses real data by default. LOD palette colors require explicit mode 4. The retained root color fallback, resident geological refinement and blade-tip shading are upstream of that diagnostic. Color corrections track their own revision, including changes to color layers.

## Geometry

The Wave 14.1 coverage experiment in e39d260d allowed a current parent to displace visible, still drawable children after a local edit. Commit 6e553123 restores the Wave 14 VirtualGeometryFrame files exactly. There is no edit-specific parent reservation, fallback rotation or readyForEditCover path. Existing focus ordering gives visible edits and their fine sibling groups priority. Updated tables become visible after the compute fence. A dirty page retains its previous drawable data until refresh. The existing camera handoff, missing-family cover, physical cut with no available finer surface and mesh-capacity fallback still exist. They do not gain priority because of a local stroke.

The retained changedAt and bakedAt stamps guard against a procedural transform with no new terrain journal revision. The manager keeps the previous partition for pending revisions, uses readyForHandoff for both cover predicates and calls preserveCover before publishing. The same guard filters ancestor availability in meshOperations. Compute mesh preflight still checks capacity. The density bounds guards, PageID retirement, collision preparation, baking, merging, export, Mesh Solid and spline ownership remain in place.

Use tools/w142_sculpt.py with the reports root to check the identical mouse path, committed subtract stroke, visible counts, fallback and differences in rendered RGB. The 960 × 540 Canyon replay holds the pointer from 55 through 164. The pre-recovery comparison binary showed fallback on 103 of 110 active ticks, with one chunk on 58. The restored path and Wave 14 kept 360–364 chunks with no fallback. A local seam at the cutting edge is visible in both, especially at frame 75. Restoring this path addresses the whole-view demotion. It leaves the original seam limitation.

## Materials and display

The camera controller, P14b generator, 512 MiB pool, 600 µs target, reduced feedback, tiling and density stay unchanged. ISOLITH_MATERIAL_EDIT_COVERAGE=0 selects the prior material edit order. The old ISOLITH_GEO_EDIT_COVERAGE name is a compatibility fallback for material edits only. Camera CoverageFirst and geometry are independent of both switches.

The resize change b3c5e448 obtains the actual initial HWND client dimensions. WM_SIZE coalesces later requests for a frame boundary. The renderer rechecks the client size, skips zero-sized targets and retires outstanding work before replacing resources. Existing DRED, clipped feedback, partial group and density protections remain enabled. Presentation diagnostics are opt-in. The two operator-reported blackouts have no individual timestamps or captured device-removal HRESULT. See reports/presentation.md and the raw traces for separate Present, GPU, queue and desktop timing. A successful resize run cannot establish uninterrupted physical monitor output.

| Measured pass | 14 | 14.1 | 14.2 |
| --- | ---: | ---: | ---: |
| Simplified moving GPU frame, ms | 46.68 | 52.08 | 55.49 |
| Full moving GPU frame, ms | 149.52 | 150.76 | 141.33 |
| Simplified seconds to 90% exact within 15 m after stopping | 1.972 | 2.064 | 2.200 |
| Full seconds to the same threshold | 6.872 | 6.187 | 5.843 |
| Generated pages per moving frame in both controls | 559 | 559 | 559 |

The controlled flights use 1280 × 720, quality 2, the same source assets and poses, no grass and 240 moving frames. Every control admitted 134,160 camera jobs in motion and zero edit jobs. About 17.4% of all visible pixels reached exact requested detail during motion. All six controls reached 90% near exact on frame 380. The slower simplified GPU sample in the integrated run is a measured limitation. These single runs cannot isolate a CPU or GPU cost change of a few milliseconds. The separate launcher comparison changes lighting and automatic grass together. See the graphs for frame distributions, wall time and the full settings.

## Evidence

Open reports/index.html locally for the scene and editor comparisons. The slider, side-by-side and difference modes operate on the original PNGs. reports/graphs.html links to the frame-level admissions, grants, timestamps and motion stability measurements. The original comparison gallery and measurements remain in audit.html and graphs-before.html. Each comparison run has its own build hash. Screenshots are taken separately from timed flights. The Intel results do not qualify CUDA or other adapters.
