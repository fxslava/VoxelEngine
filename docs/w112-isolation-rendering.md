# Isolation Box rendering and residency

For user controls, picking and the world bounds contract see [isolation controls](w112-isolation-controls.md). The [Wave 11.1 streaming guide](w111-section-streaming.md) describes the underlying Vista and feedback pipeline.

## Rendering

The camera pass and PageID dispatch bind the same two additional float4 rows in VoxelWorldData. The XYZ coordinates are the box minimum and maximum. The minimum row's fourth value is zero when inactive, +1 for inside or −1 for outside. Unordered or nonfinite preview bounds disable the box. The existing section plane still supplies a hardware clip distance. The isolated terrain shader tests the interpolated world position per fragment, including triangles that cross multiple faces with all vertices outside the box. A simultaneous section takes the intersection of both retained regions.

One CPU pass per enabled plane selects candidate pages from the ordered incoming and surviving density handles. Face 0 is the infinite section. Faces 1 through 6 are −X, +X, −Y, +Y, −Z and +Z. When a plane lies exactly on a page boundary, the owner on the retained side supplies the density. A candidate carries its original mesh index so the GPU can check the final draw mask after mesh pressure substitutions. A homogeneous solid can have a valid cut even if its ordinary mesh has zero triangles.

The compute pass snapshots original density pairs across a 33 × 33 grid per candidate. Each fenced frame has its own upload buffer for up to seven candidates per slot. Packed candidates share lazily allocated blocks. A block holds one 2,048 byte Marching Cubes lookup table and one 2,208 byte record per density slot. At 1,536 slots, two frames of one block each occupy 6,787,072 bytes plus 516,096 bytes of candidate upload storage. Each frame can grow to seven blocks in the worst case. The blocks survive deactivation for reuse and retire with the manager. The graphics queue never reads the mutable density pool.

Finite cap quads are trimmed to the two tangential extents in the vertex shader. This preserves coordinates in the original cells. The pixel shader uses the Wave 11.1 marching-cubes classification for cave openings, holes and disconnected solids. Inverting swaps all six cap normals. Section pixels outside the retained box region and box pixels beyond the section are discarded. Cap fragments use depth testing and the existing 1.25 world-position marker.

Grass visibility uses a conservative 1.15 m patch radius. Actual blades and debug plants are tested by root position. Clipping does not regenerate blade or tint caches. The field pass can display retained surfaces and caps together. A solid section restricts display to caps. A raw field slice uses the box predicate directly. Field Solo remains a field compositing choice. Under atlas pressure the planner excludes wholly hidden pages and favors cap support, including the half-cell trilinear interpolation halo.

## Demand and recovery

Vista classifies roots, child candidates and delayed PageIDs against closed page intervals on all three axes. For an interior view, a page separated from the box on any axis is rejected. For the exterior, only strictly enclosed pages are rejected. Crossing pages include solid density even without surface occupancy. Both page owners remain eligible at exact face contacts. A change of retention sign or activation resets the feedback epoch. Moving coordinates invalidate the Vista partition only when a snapped boundary changes. Existing ancestor funding, edit handoff and bounded idle retention remain in effect.

The PageID shader rejects cap markers and checks the same box predicate as the camera. The material pass filters delayed requests by brick support including the low interpolation halo. The section CSV adds box_sign and lower and upper XYZ coordinates. Geometry is still demanded from Vista for exposed interiors even though the cap itself does not emit a surface PageID.

## Replay

Use the verified Release build and the current Mountain asset map. Inside the registered benchmark lock, run the following command with a fresh report directory.

~~~powershell
py -3.12 -B tools/w112_isolation.py "$reports/isolation"
~~~

The Mountain route exposes the painted contacts, sculpts a detached solid, excavates its center, paints and undoes a continuous volumetric stroke and combines both inspection tools. MountainCaves includes a 31-step face sweep. Both routes test inside and outside, travel into and beyond the volume, return around its side and disable isolation. Optional arguments include `--scene MountainCaves` or `--scene Mountain` and `--grass`. Use `--audit` for an offline check of an existing capture set.

The checker compares the actual command sequence and bounds with the geometry trace, verifies captures and cap passes, checks invalid PageIDs and reports every uncovered frame. Five consecutive uncovered frames under one retention sign fail the automated check. The recovery interval must end with at least ten consecutive covered, visible frames and include post-disable feedback. Inspect retained images for holes and contours independently. Reported timings include readbacks and scripted editing. Use the separate timing-only section sweeps for the Wave 11.1 comparison.
