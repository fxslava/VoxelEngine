# Wave 14.2 source audit

## Evidence and scope

The chain 1811b2ac → 3ce4977e → 164b3e7f → 00a34547 is ancestral. The final interval contains 31 non-merge changes and 21 merges, 111 changed files. The held reports include a chronological path inventory in commits.txt and reconstructed resolutions in merges.txt. Git remerge-diff identifies one manual conflict in 156e2caf. Its resolution kept both linked selection reconciliation and the detached preview dirty flag in proceduralPanel.inl. No scheduling or shader conflict was resolved there.

The review follows the editor, BrushFirst and collision contracts from Wave 13, the asset, layer, cut, alpha, Placer and Intel regression notes from 13.1, the geometry, mesh, density and export contracts from 14 and all three 14.1 reports. See also the [accepted grass contract](w10-distributions.md), [hybrid storage](architecture/hybrid-modeling.md) and [geological residency](w12-residency.md). The historical reports describe different startup environments. Their timings do not form a controlled regression pair.

## B. Geometry and sculpt regeneration

**Confirmed change with reported visual regression.** e39d260d, integrated in de18e8b6, introduced an enabled-by-default geometry policy behind ISOLITH_GEO_EDIT_COVERAGE. That name also controls the material planner. In VirtualGeometryFrame::takeRefresh an overloaded batch of at least three jobs can reorder up to a third of its entries ahead of siblings. It can then rotate an entire sibling octet. Residency::plan nominates dirty visible coarse pages and their parents. VirtualGeometryManager::tick extends handoff retention beyond pending terrain revisions. flipTables asks readyForEditCover to demote a dirty child as soon as its clean parent has caught up. selectCover can therefore replace a whole family, hiding small edits while measurements count coverage as valid. The prior route used readyForHandoff and focused sibling refreshes. The shared policy switch makes the old comparison unsuitable for isolating either scheduler.

**Retain.** changedAt and bakedAt stamp local CSG changes without a journal revision. Keep regressesFrom for contraction and available-parent bits, along with bounded density sampling, PageID retirement, existing focus grouping and the section trace. The correct rollback target is the production scheduling call chain only. The geometry grant is independent of virtual material camera demand. 9f346fc6 revised measurement windows rather than renderer policy.

**Intentional, outside scheduling.** 8e3c88f6 and d4a43398 changed contact snapshots, cancellation and spatial guards. 82ae08e5 changed baking and merge destinations, with tests in 230eac36 and 1ee3aef2. e8472af6, d89c0454 and 0d0a684e protect conversion and preserve unrelated authored masks. They operate on authored density and collision, not material camera grants. Keep the Wave 14 Mesh Solid and export paths, including 9dff10a2 footprint propagation.

## C. Grass distribution and tint

**Confirmed diagnostic default.** ab429a30 changed GrassPass from off to automatic on a live Grass distribution. It chose mode 4. In grass.hlsl the final mode-4 branch overwrites shaded color with turquoise, orange and blue according to draw LOD. The accepted launcher and Wave 10.1 use mode 3, REAL=1. Explicit mode 3 alone on this revision defaults to a diagnostic constant suitability. 86d6e844 forces GEO_EVAL=0 on the evaluation launcher. The stock recipe uses evaluation=true. OutputPass suppresses grass entirely in that isolated view. Thus the default route, launcher and evaluation captures disagree. A nonzero chunk count in the launch smoke never tested blade color.

**Preserve and verify.** f9eb4d4d added voxel color per root, ea8f3a2c separated regional vegetation and tint edits, eda6b7ef retained physical refinement distances. grassGeometry.hlsli still samples the source field, scene fallback and resident material trilinear footprint without adding demand. The 5-bit cached color, revision and retry stamps and blade-height tint interpolation still execute before the debug override. ab429a30 adds 48-byte distribution rules at the head of the existing correction buffer, uses the vegetation padding word as count, sums enabled masks with density and inversion and tags touched color chunks. A scalar assignment replaces suitability. An unassigned row uses the real VVM channel zero. The height seed is 4097² floats. Visibility, HiZ and shape pools retain their original ownership. Watch the source fallback and invalidation under color edits. ab429a30 also leaves a stale Invert flag when removing a mask, which inverts the source suitability after detachment. Disabled Surface color rows suppress legacy Colormap corrections because GrassFields requires an empty row list. Updating only color rows does not refresh these corrections. The existing graphics settings own the six tint parameters. The distribution inspector exposes density but omits those settings.

## Cross-subsystem inventory before image comparison

| Area | Finding | Classification |
| --- | --- | --- |
| A | The camera controller and 600 µs target agree between both revisions. d5748abd and df9528b8 introduced and then relaxed UMA pacing before Wave 14. e39d260d and 17058f5b changed edit priority. | Throughput loss needs matched measurement |
| D | 9340b05e adds the authored palette and albedo path. ac051a46 covers shared color footprints. The stock path should have no active stack tail. | Intended, verify measured shader path |
| E | The evaluation launcher forces full lighting and bypasses the old lightweight presentation. | Confirmed startup difference |
| F | 17bf7cc3 clips PageID jitter and retires resized visibility. bdd44b7d changes resize replay. Prior Intel warm-up failures predate these changes. | Device removal mechanism unresolved |
| G | 6bbea486 removed the initial selected identity except in replay. The viewport can request Selected with ID zero, filtering out every visible stream. | Confirmed broken entry path |
| H | 78d68176, 6bbea486, 9e4b7b7f, 330f1ba8, cd6dd304 and b03d9850 separate interaction state and capture. 2c3c9b47 seeds box bounds. 7a5e5ede raises the interactive minimum to a cell. | Intended, retain independent targets and explicit deselection |

Compare both direct scene startup and the flags of the supplied launchers. Wave 14's saved geometry demo includes different authored cuts and mesh placements. It cannot serve as a pixel oracle for unmodified Mountain. Use verified identical Mountain inputs for controlled runs. Preserve the first new device failure before deciding whether another test has a distinct hypothesis.
