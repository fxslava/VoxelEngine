# Wave 15.1 · Composed density for vegetation

## Source and lifetime

[SurfaceDensity](../src/renderer/passes/grassSurface.h) supplies fixed L0 pages to the native vegetation pass. The units are those of [computeDensity.hlsl](../src/shaders/computeDensity.hlsl). All axes advance by the X voxel pitch. On Mountain this gives 0.48828125 m per sample and 15.625 m per page. Deriving Y pitch from the nominal vertical world extent would displace roots.

The cache uses the native Vista occupancy predicate [Density::occupied](../src/dxcompute/density.cpp) in a bounded neighborhood of the eye. It considers virtual terrain column crossings, edited owners, the CSG spatial index and frozen occupancy. This conservative test can admit homogeneous pages, especially inside complex voxel stacks. A page can hold several disconnected surfaces. The search runs after movement by a quarter page, a range change or a source change. The nearest pages win under pressure.

Each funded page runs the same density program as native geometry. Frozen inputs, edited bytes, virtual height and masked voxel layers feed the seeded procedural stack, including cutters and Mesh Solid fields. Static Mesh draw instances and legacy standalone heightmap components do not participate. Reusing the current mesh pool would require matching resolution and carefully fencing page reassignment across queues. Separate composition spends extra work on coincident L0 pages and avoids keeping render pages or material pages alive.

| Startup variable | Default | Bounds | Meaning |
| --- | ---: | ---: | --- |
| `ISOLITH_GRASS_SURFACE_PAGES` | 256 | 1–2048 | Density pool slots |
| `ISOLITH_GRASS_PAGES_PER_FRAME` | 12 | 1–64 | Successful jobs per tick, also limits pending attempts |
| `ISOLITH_GRASS_SCAN_PAGES` | 10 | 1–32 | Maximum search radius in L0 pages |

A slot holds 33³ 32-bit words in XZY order, including the positive halo. Only the low byte carries concentration. The default pool costs 35.095 MiB before frame uploads and separate vegetation buffers. At the default job cap, up to 431,244 density sample sites are dispatched per tick. This upper bound gives neither measured throughput nor an instance count. The scan cap can limit requested distances on fine grids.

## Publication and editing

The private compositor reads the editor's current provider, including the shared terrain base, private delta and active preview. A cold owner queues I/O. A page waits unpublished for all eight owner combinations. A change in provider or grid clears the ledger. Local revision checks cover the positive halo, preview replacement and withdrawal. CSG refresh intersects padded page bounds with the old and new influence regions. A global intersection change can invalidate the world. A concurrent publication triggers a second dependency check before dispatch. A change after that check is observed on the next tick.

The direct queue writes the density UAV, transitions it to common and reads the buffer through implicit SRV promotion. The render pass rebinds the renderer descriptor heap and grass signature after density dispatch. Existing frame fences protect upload and descriptor reuse. There is no new GPU readback or explicit fence wait in the cache. CPU work still includes registry refresh, short locks, broad-phase tests, staging copies, allocation on growth and CSG program packing. A large mesh field can be expensive even though its payload is shared by jobs in one batch.

## Projection reference and limits

Run `python -B tools/test_w151_surface.py` for the independent CPU model. It uses synthetic bytes. It does not exercise the native driver, shader compiler or editor.

A scalar greater than 127 denotes solid material. Bilinear evaluation of the two endpoint slices gives concentrations a and b. Their trilinear interpolant is linear along an axis inside one voxel. For a classification change the exact root fraction is (127 − a) / (b − a). The negative analytic gradient points out of the solid. The prototype resolves dominant-axis ties in Y, X, Z order. When a cube boundary splits an interval, assign the root by depth, giving exact ties to the upper cube. At integer splits the crossing interval owns its endpoints. A floor exactly on the upper plane has fraction 1 in the lower interval and no crossing in the next one. Discarding that endpoint would lose a whole flat floor.

- Of 1,536 rays through 512 seeded random cells, 425 passed the crossing and dominant-axis tests. Analytic normals matched numerical central differences to seven decimal places in the double-precision reference. This says nothing about exact agreement with rasterized marching-cubes triangles on curved cells.
- A clipped byte sequence of 254, 0, 254 has crossings at 0.5 and 1.5 voxels. A naive two-voxel distance step misses both. A thin slab confined to (0.2, 0.8) between samples never enters the field and cannot be recovered by any projection over these bytes.
- Five crossings on one vertical ray in two adjacent eight-voxel cubes retain distinct world interval keys. A single winner per lane per cube preserves at most two of those five on that ray. Nearby jittered rays can retain other layers. Thin stack coverage and layer competition need visual review.
- For one dominant projection and equal lattice pitch, projected samples per unit surface area scale by the largest absolute normal component. The diagonal limit is 1/√3 of axis-aligned density. Quantization and nearly flat gradients can move a candidate between projection axes after an edit.
