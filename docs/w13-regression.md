# Wave 13 integration and regression report

This development build starts from 0.12.2 at `1811b2ac`. It targets native DX12 Release on the Intel UHD 630. CUDA was disabled. The GPU work ran serially under the workstation adapter lease. The evidence paths below are relative to the slot's `reports` directory. Open `index.html` there for full-size captures and before/after sliders.

## Editor and brushes

The [editor guide](w13-editor.md) describes the shared controller, preset migration, global modes, material authoring and shortcuts. The [Clay Buildup notes](architecture/15-clay-and-masks.md) describe the surface response model. Terrain sculpting and field painting use separate target and history backends. Mode changes pass through the same controller. Brush selection, adjustment, navigation, inspection handles and object manipulation have exclusive interaction ownership.

* 32 shortcut, settings and alpha tests passed. The ImGui input replays covered panel reopening, keyboard and toolbar switching, reactivation, last-brush restoration, radius, strength, hardness, temporary adjustments, cancellation, undo and both redo bindings. The right mouse button retained flight while WASD and QE were pressed. Normals and Cross Section survived mode changes. Separate section and box replays passed. See `global/brush/input.csv`, `brush/workspace` and `input`.
* The 60 Hz held masked cut's maximum step fell from 0.250 to 0.054 voxel pitches. The moving cut went from 0.235 to 0.058. At the same held exposure total travel also changed from 8.867 to 4.500 pitches. Maximum final spread over 30, 60 and 120 Hz was 0.033 pitch. The curves are CPU displacement measurements. Native DX12 checks covered signed clay and smoothing and actual editor cut captures used a 10 m radius. The regular subtract operation remained separate. See `clay-curves`, `brush/held` and `brush/moving`.
* Native density checks passed with the DX12 debug layer, including the seam and cancellation checks. The final source tests passed 3,234,368 channel comparisons, maximum UNORM error 0.001961. CPU sampling support tests covered signed faces, edges, corners, all 13 levels, anchors, undo and overflow. See `density.log`, `source-final.log` and `support.log`.

## Material assets

Mountain and MountainCaves acquire six editable presets and four mask assignments on opening. Saving embeds the migrated data without changing the shipped input files. Legacy values use the stock path. Authored values are preset-relative multipliers and discrete palette choices, including the relative frequency of each component's first mineral. Octaves remain global. The current editor exposes one terrain per document.

The panel replay ran a new asset, Weathered granite duplication, ridge assignment, a 32-frame ImGui stroke, fractures 1.85, stratification 1.5, sediment 0.35, shared talus assignment, P14b to P7a and back, removal, default coverage, undo, save and reopen. Panel actions used the command handlers. The drag used viewport events. Nine field updates each published visible work on that frame, even while the preceding assignment was still converging. The reloaded stack matched the save. The independent sample's mean absolute grayscale change was 5.54 levels. See `final-material/validation.json` and the session and reopened captures. This checks appearance and state changes without claiming pixel identity for all views.

## BrushFirst on Mountain

See [page invalidation](w13-page-invalidation.md) for ordering, revisions and configuration. The 1280×720 replay used CoverageFirst at 600 µs, P14b, 8× feedback per axis, 8× tiling, 512 MiB pool and VSync off. Camera and brush targets are soft. GPU timestamps are calibrated. `brush-ordered` contains PNGs and a directory audit. `brush-timing` repeats the trajectory with capture and the extra audit disabled. Measurements below use the latter. These short windows are specific to this route.

| Active interval | Samples | Median frame | p95 frame | Median action to relevant GPU pass end |
| --- | ---: | ---: | ---: | ---: |
| Before painting | 26 | 37.31 ms | 39.31 ms | — |
| 9 m overlapping scalar strokes | 10 | 39.02 ms | 40.46 ms | 75.69 ms |
| 3 m BC7 color, restricted cache | 12 | 40.50 ms | 42.60 ms | 78.96 ms |
| 6 m BC7 color | 10 | 38.99 ms | 40.03 ms | 75.95 ms |

The proxy starts at the CPU Editor actions scope containing the dab and ends at the GPU lighting or field overlay pass. It includes queue depth. It cannot measure display scanout or guarantee every affected texel was visible. All ten scalar edits and erase, undo and redo published direct work in the input frame. The camera received 5,660 jobs during the ten strokes. Physical owners rose from 80,401 to 86,061. The original implementation fell to 566. Dirty count peaked at 44,305 during the stroke and 45,868 after history operations. Direct demand drained at frame 212 and the last affected owner at 214, 62 frames or 2.29 s after redo. No feedback overflows occurred in the stroke.

There were 293,149 owner intersections, 243,034 coalesced invalidations and 5,810 refresh jobs. Of those, 3,127 had already refreshed within 64 frames. This counts changed inputs as well as potentially redundant work. Median brush bake was 2.124 ms, with 2.645 ms p95. Mandatory tagging cost 0.612 ms and total estimated edit preparation including shared detail was 0.820 ms, slightly over the 0.800 ms target. Median combined variable GPU cost was 5.157 ms against 6.5 ms. The shared planner measured 10.688 ms including tagging. Camera bake measured 2.026 ms despite its unchanged 600 µs target. These figures overlap and should not be added together.

**Visible limits.** Wide strokes show a temporary low-detail region while clean fallback samples cover withdrawn fine pages. A deliberately restricted 128-tile slice cannot hold the full BC7 cut and shows missing coverage. The complete cut returned at 1,024 tiles. The color overlay uses its own revision-checked field atlas. A geometry-only sculpt reveals world-space samples without changing the material function. These paths do not produce artificial geological rebakes for timing.

## Grass and physics

The isolated geological view intentionally suppresses grass. A separate check used the optional lit pass with the private Mountain L2 mask and colormap derived from the verified 16-bit albedo and height seed. Its VVM trace had 262,144 patches. Near draw counts changed from 1,557 to 931 after density removal, back to 1,557 on undo, and 931 on redo. Tint edits also exercised cache blending. See `grass-real`. The normal asset map was restored after this check.

All 26 physics tests passed. The [terrain contact guide](w13-physics.md) describes the frozen-layer fix and the transient Jolt probe. The latest four passes in `contact-qualified/physics.json` verified the slope, a 3.25 m cut, 43 collider replacements, the cave roof, sphere contacts and both saved scenes. The production virtual materials stayed enabled.

**Unresolved hardware issue.** Three earlier Mountain starts reported DXGI device hung (0x887A0006), including one after serializing collision submissions. A 100-frame debug-layer check, the later physics replays and the final material sessions succeeded. The failures did not supply usable breadcrumbs. Root cause and long-session stability remain unverified. Earlier logs remain under `brush/brush`, `physics-final/Mountain/reopened` and `ordered/Mountain/stock`. The CUDA changes were not built or tested.
