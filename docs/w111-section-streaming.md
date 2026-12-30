# DX12 section streaming

The editor keeps a world axis, offset and retained side. A live terrain cut
uses the signed plane `dot(sectionClip, float4(world,1)) >= 0`. The draw and
PageID dispatch each bind this plane on the last used row of
`VoxelWorldData`. The zero vector means inactive. Raw field inspection
(`fieldOnly`) deliberately leaves terrain visibility and feedback unchanged.

## From Vista to the cap

1. Vista still defines a disjoint, camera-centred partition. Before occupancy
   queries, convert its LOD0 anchors to cascade coordinates. A page at level
   L covers the closed interval from k to k+1 scaled by
   `32 * voxelSizeX * 2^L` from the grid origin along the cut axis. Use the
   renderer's uniform X pitch even if the configured Y extent differs.
   Reject only pages wholly outside the retained half-space. Snap the CPU
   membership test to LOD0 page faces, with transform roundoff allowance.
   Plane movement within a slab updates the GPU plane continuously and
   preserves the cached roots. Both owners survive an exact face contact.
2. Run the same classification for children during adaptive or fixed
   refinement. A solid height column or immutable layer may have no
   marching-cubes surface. For crossing pages, include such solids in the
   occupancy query so the cap can read them. Retain normal halo reads.
   Ancestors of the retained and crossing children are still funded and
   allowed to cover incomplete finer regions. Authored field residency is
   independent of this geometry partition.
3. Preserve the existing admission budgets, coldest eligible replacement,
   sculpt handoff and bounded idle retention. When pressure allows, even
   moving the plane briefly outside the world retains recently drawn pages
   for the usual 24-tick grace window. This grants no additional slots.
   The renderer takes its section data from the post-fallback draw cover.
4. As of Wave 13.1 the depth-tested cap marker of 1.25 identifies a
   solid cut in PageID and procedural geology. It can contribute to
   the current Vista without admitting the sky, raw field slices, empty
   cavities or a hidden surface behind an opaque cut. The ordinary terrain
   marker is 2 or greater. Other consumers, including grass, can still
   distinguish the two surfaces. See [cut shading](w131-cuts.md).
5. The usual fenced PageID readbacks continue during drags. Validate LOD
   and flattened index before constructing the key and reject fully hidden
   delayed hits before path refinement. An orientation change, side flip,
   activation or deactivation advances the feedback epoch. W6 filters
   delayed brick demand against the current half-space, retaining the low
   halo needed by its trilinear footprint. A valid delayed hit on an
   intersecting page can still heat that page.

## Reading the evidence

Set `ISOLITH_SECTION_TRACE` to a private CSV path for the native editor.
Use a fresh file for each run. As with other device measurements, serialize
runs with the leased adapter lock and pause compilation. The trace adds no
GPU waits. Each row describes one geometry tick.

| Columns | Interpretation |
| --- | --- |
| tick, axis, plane, positive | Geometry tick, axis (-1 inactive, 0 X, 1 Y, 2 Z), world offset and retained direction |
| vista_us | Host time for the Vista sweep, occupancy, budget and feedback refinement, ending before dependency expansion |
| roots, rejected_roots | Funded roots and wholly clipped candidates before occupancy. Repeated counts describe the cached partition |
| rejected_children | Refinement candidates culled before occupancy this tick |
| feedback_ids, clipped_ids, invalid_ids | Delayed unique observations, valid but now hidden IDs, and malformed or out-of-grid IDs. Sky pixels never enter the compact list. Solid cap pixels qualify during inspection |
| requested, parents, missing_requests | Desired leaves, extra ancestors, and outstanding admission candidates including dependencies |
| resident, visible, fallback, uncovered | Allocated slots, CPU-selected draw keys, covering parents and unresolved leaves |
| fills_total, evictions_total, refreshes_total | Cumulative ledger operations across all levels. Difference consecutive rows for churn. A fill reserves a slot and may await terrain I/O |
| vista_cull | 1 for normal section bounds rejection |

Use `ISOLITH_VG_TIMELINE` for timestamp evidence. Pair the timeline's
`Geometry tick` marker value with the geometry CSV tick. GPU
`PageId_Feedback` spans the dispatch, deduplication and copy. Add the CPU
`Prepare PageID` and `Record PageID` durations for graph preparation and
command recording. The older `Read PageID` scope is nested inside preparation
and measures only the fenced readback drain. Compare this narrower scope
across revisions that predate the two outer scopes. The interval between
`Vista demand` and `Dependencies` markers gives a comparable host timing on
older builds. `Section material rejects` counts delayed W6 bricks filtered on
the CPU. Use the material trace for requests, misses and overflows.

For a diagnostic control, launch a separate process with
`ISOLITH_SECTION_VISTA=0`. This bypasses the Vista half-space rejection
while retaining crossing density, actual drawing, clipping and both GPU
feedback producers. Compare the same camera and plane trajectory, then
remove the override. Changes in the selected LOD and budgets can alter
pixels even with equivalent section boundaries. After disabling a cut,
check uncovered and fallback counts alongside the final image and a
matched uncut control. A zero uncovered count alone cannot establish
that the image has recovered.
