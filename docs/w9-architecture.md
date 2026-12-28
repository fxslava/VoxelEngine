# Wave 9 • Virtual voxel masks

A mask is an immutable world-space scalar field. The editor associates it with a scene independently of the terrain journal, procedural graph, mesh cache, virtual material atlas and lighting. A geometry edit changes **where** the renderer evaluates the field. It never relocates its samples. RGBA are four unrelated linear weights in [0,1]. There is no sum-to-one constraint and no conversion to or from terrain base color.

For the source transform, green extraction and exact bake commands see [conversion](w9-conversion.md). For channel and diagnostic controls see [the mask inspector](w9-mask-inspector.md).

## Ownership and persistence

- The optional scene member `voxelMasks` names a sibling VVM file and contains a `channelNames` array. Files without this member keep their original interpretation. A new scene has no active binding. A migrated empty scene uses a valid 40-byte file.
- [SceneSerializer](../src/scene/sceneSerializer.cpp) checks metadata and handles JSON round trips. [EditorScene](../src/editor/editorScene.cpp) resolves mapped reads in the candidate registry and activates the reader only after accepting the scene. The active view retains a shared reader and session-only channel, tolerance and mode. Disabled visualization releases the active GPU pool. The CPU reader remains available to the inspector.
- The editor's explicit save streams the original indexed pages, verifying every page independently of cached hits. It writes `masks.vvm` into the unique generation beside stored layers and records bytes and checksum in `voxelSnapshot.files`. The binding sets `snapshot` true. The JSON replace is the transaction commit. The resulting scene and its generation travel together. New saves never write through the source map. The material recipe and terrain snapshot retain their own paths.
- [Store](../src/core/voxelMasks.cpp) rejects malformed headers, lengths, keys and ordering on open. It validates support, CRC and mode at read time. CRC covers payload bytes only. Pin the whole file by the migration SHA-256 or the scene snapshot manifest to detect changes to an otherwise plausible key or header.

### VVM1, little endian

| Region | Bytes | Contents in order |
|---|---:|---|
| Header | 40 | Magic VVM1, u32 LOD, group count and codec, f32 origin XYZ and isotropic pitch in metres, u32 page count and attachment flag |
| Directory | 20 per page | Signed i32 XYZ chunk, u32 group, u32 CRC32. Strict ascending group, Z, Y, X |
| Support | 8 per page | u64 bit at x + 4z + 16y, local coordinates in 0…3 |
| Attachment | 32 per page | Sixteen signed i16 heights at x + 4z. One unit is pitch/1024 relative to chunk minimum Y |
| Weights | 64 or 256 per page | Four 4×4 XZ planes in Y order. Codec 1 is BC7_UNORM mode 6. Codec 0 is RGBA8 |

The directory precedes all payloads. Row i starts at 40 + 20 × count + i × stride, with stride 104 or 296. Keys omit all-zero pages. One group covers logical channels 4g through 4g+3. Up to 64 groups and 4,194,304 directory rows are accepted. Stored pitch is independent of the mesh LOD. At Mountain L2 the chunk edge is 7.8125 m, at L3 it is 15.625 m.

4³ fits one BC7 block per plane, one 64-bit support word and the existing signed chunk-addressing convention. A 2³ layout would pad every plane. An 8³ layout amortizes the directory but increases the Y span over which a thin shell must pay for empty voxels. Mountain occupies about 22% of allocated 4³ cells at L2. This is a geometric trade-off, not an 8³ benchmark. Metadata makes the complete file ratio about 2.55× even though the weights alone shrink by 4×.

## Sampling and attachment

Both [CPU](../src/core/voxelMasks.cpp) and [DX12](../src/shaders/voxelMask.hlsl) compute grid XYZ by subtracting the stored origin then dividing by pitch. Cell centers are i + 0.5. Floor division by four addresses negative chunks. Each contributing tap resolves its own key and support bit, including across chunk seams.

Free volumes use eight trilinear taps. Attached fields take four bilinear XZ taps. At each tap, test floor(grid Y), then the cell below and above, keeping the first supported cell. The conservative Mountain shell can represent several Y cells on a steep footprint. Compute weighted height divided by supported coverage. The **weight** retains zero contributions from missing support. Reject a query farther than the configured vertical tolerance from that height. The default 1 m matches the interpolation diagnostic. The tolerance can be smaller than a voxel. It cannot extend the local three-cell search or identify unrelated surfaces inside the tolerance. A vertical difference is appropriate for this source heightmap and does not model arbitrary overhang normals.

Prefer L2 for Mountain. The converter's complete-lattice reconstruction within 1 m on its steep subset is 97.81% at L2 and 85.39% at L3, with lower mean absolute weight error at L2. The steep subsets differ. These figures precede BC7, sparse filtering, mesh simplification and residency. L3 uses about 26% of the L2 bytes.

Mode 6 shares one interpolation selector across four weights. Mountain uses only R. Independent ramps and random channels show substantial threshold error and nonzero leakage into individual zero channels when other channels are nonzero. The support word protects fully absent texels. Retain the RGBA8 path for independent masks and evaluate each new group against that reference before enabling lossy compression.

## Streaming and diagnostics

The CPU directory has one extra four-byte slot handle per row. A mutex guards the page reader and intrusive LRU, default 8,192 slots capped at 131,072. Validated reads only can replace existing entries. A sparse miss does no disk I/O. RAM figures count directory/handles and actual slot storage, excluding stream buffers, allocator overhead and the separate renderer's planning vectors.

[The DX12 pass](../src/renderer/passes/voxelMaskPass.h) owns one active group, a power-of-two hash table at most half full and a physical pool of the smaller of indexed pages and the configured capacity (default 131,072). Per-frame upload buffers hold a directory and up to 4,096 page records. Pages remain packed on the GPU. The pixel shader decodes the chosen BC7 component from the raw buffer. This path does not use a hardware texture filter.

Asynchronous planning ranks squared distance with a 16× penalty outside the padded camera view. A constrained pool replans on motion or turn. Existing selected owners survive. Reads are issued in batches and ready pages replace unselected owners in direct-queue order. The table and physical pages share a buffer and transition together for pixel reads. Frame references keep retiring pools alive. The pending sentinel means indexed but unavailable. A missing required resident tap suppresses the result, preventing stale recycled weights. An absent key contributes zero. There is no geometry or Vista queue allocation for masks. The graph samples the terrain world-position buffer after tonemapping and blends only into the display target. CUDA can preserve the dataset and render the scene without this visualization pass.

`ISOLITH_MASK_MODE` selects 0…6 in inspector order. `ISOLITH_MASK_CHANNEL` is zero-based. `ISOLITH_MASK_TOLERANCE` uses metres. `ISOLITH_MASK_CAPACITY` limits physical pages. `ISOLITH_MASK_TRACE` names a CSV with cumulative requests, uploads, evictions, cache reads/hits/errors, occupancy and separate GPU, staging, directory and LRU bytes. Misses count issued page requests. Snapshot export also reads verified pages, so use unsaved flights for cache timing. A cold pool means newly constructed renderer state. No OS file cache flush is implied.

## Regional geometry-change contract

[TerrainStore](../src/compute/svo/terrainStore.cpp) remains the owner of regional revisions. Its invalidation projects world bounds into 32-cell owners at L0 through L10, expands by two sample widths on either side for gradients and transitions, clips to grid bounds, and marks Y intervals in sparse XZ columns. Preserve separate old and new extents when moving or removing geometry. `invalidateWorld` is a producer operation for logical changes. Failure requires retry. Consumers must never issue synthetic invalidations to query freshness.

A future consumer should record the owning scene, region and dependency keys with each build. Use `capturePreview()` and `revision(key, frame)` for the relevant terrain owners and their sample halos, in each key's own LOD units. Compare dependency stamps again before publication, including removal and preview withdrawal. Serialize final comparison and installation against terrain publication with `holdPublication()`. Keep disk access and GPU waits outside that gate. Use the same rule for commits, undo, redo and edits crossing owner boundaries. A scene swap invalidates all old dependencies. The committed save generation and Vista feedback are insufficient as per-region preview identities. The baked mask remains immutable. Any changed surface must be sampled anew at its actual world position.

## Future GPU Distributions contract

These are design requirements only. Stable instance identities derive from world coordinates and a deterministic seed. Camera motion controls residency. Separate instance records from generated geometry residency. Partition grass into spatial chunks containing 16×16 instances and larger 256×256 distribution blocks. Give each grass LOD an independent fixed-size generated-geometry pool. Regional changes must invalidate intersecting instances and cached geometry, then repeat terrain intersection and mask-weight sampling. A missing mask page must remain distinguishable from a resident zero.

Sample terrain base color at the grass root through the material system independently of the scalar field. Use vertex color to control blending from root tint toward intrinsic tip color. Material revisions must invalidate affected cached tint even when geometry revisions remain unchanged. No vegetation draw, generation or pool is part of this mask pass.
