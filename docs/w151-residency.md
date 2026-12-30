# Wave 15.1 · Sparse distribution residency

A newly created first Distribution Layer enables **Voxel surfaces (all layers)**. Existing scenes can opt in with the same checkbox. For tests, set `ISOLITH_GRASS_VOXEL` to 1 for volume placement or 0 for the Mountain height path. The environment override applies to the running editor. A scene retains its own setting.

## What owns a root

Wave 15 starts with a jittered XZ cell, looks up Y and a normal in a 4097² Mountain seed and probes the current GBuffer near that height. There is only one starting point per cell. A deeper floor, a ceiling and a wall can each be absent from that neighborhood. The correction also depends on the current depth coverage. The original XZ torus and height seed remain available for the single-surface case.

In volume mode [SurfaceDensity](../src/renderer/passes/grassSurface.h) asks the same conservative occupancy question as native Vista at L0. This includes hybrid terrain, stored voxel edits, the CSG spatial index and participating source layers. The planner searches within a bounded distance of the eye. It does not inherit Vista's camera-dependent cascade choice, triangle order, geometry-page IDs or draw list. It invokes the native density compositor on a private pool of 33³ samples per page, including the positive halo. This costs an additional composition on a cold page. It also allows a vegetation root to outlive the geometry and material pages previously used to draw it.

[GrassVolume](../src/renderer/passes/grassVolume.h) divides each ready L0 page into N cubes on each axis. N is the requested number of 16-cell groups per page edge, rounded to the nearest integer and clamped to 1–32. A cube never straddles density pages. On Mountain a 15.625 m page at requested 0.24 m spacing gives N = 4, a 3.90625 m cube and actual tangential spacing of 0.244140625 m. Changing requested spacing may change N and therefore regenerate the lattice. Ordinary camera movement and geometry LOD selection never change N.

Each admitted cube gets 256 lanes. [The placement shader](../src/shaders/grassVolume.hlsli) jitters tangential rays on three axes, checks adjacent quantized samples for an iso-127 transition and interpolates within the bracket. The dominant normal component selects one axis for each crossing. A stable hash chooses among competing crossings in a lane. The spatial address includes the absolute tangent cell, axis and crossed L0 interval. The 32-bit hash used for variation can collide and is unsuitable as a database key. The page slot is only an address for fetching samples. The separate nonzero chunk identity is an allocation serial used to reject stale feedback.

## What runs each frame

1. The CPU refreshes the bounded page list when inputs, range or the discovery window change. On Mountain the discovery window moves after a quarter-page displacement. Waiting on a missing input would stall rendering, so a page stays absent until the contributing data can be staged.
2. The planner ranks cube bounds by distance to the eye snapped to quarter-cube steps. A quarter-cube margin covers the snap. Absolute XYZ breaks ties. It visits the nearest pages first, narrows the search as the nearest set fills and retains at most twice the configured chunk capacity in selection scratch. A reusable index matches surviving spatial keys to their previous physical slots. An unchanged stationary view reuses its ranked list.
3. A withdrawn or superseded publication immediately loses its roots, even if the regeneration budget is exhausted. The planner grants new groups nearest first. Dirty groups run placement on the GPU. The renderer retains the existing HiZ, indirect draws, mesh LODs and separately budgeted blade geometry pools.
4. The recycled, already-fenced frame carries four feedback words per chunk. Bit 31 of the LOD 0 count means every lane missed before mask, slope, distance and occlusion tests. The planner accepts the bit only for a matching live allocation. It records the miss against the logical page and revision and recycles the slot. A page has one 32-bit mask per local YZ row. Empty rows and fully rejected pages skip future candidate enumeration. There is no per-instance CPU download or new fence wait.

## Edits and transitions

Terrain and preview changes recheck the local page and its positive sample owners. A changed contributor invalidates all dependent page publications. CSG movement covers the old and new influence regions. An explicit spatial invalidation expands by two density samples and reopens the affected negative-cache cells. A new page publication always clears the complete rejection mask for that page. The invalidation unit for these publications is a page, so a small edit can re-evaluate several cubes and neighboring pages.

A density mask edit uses the field interpolation footprint and dirty bit 4 to check admission on retained roots. A masked-out root still counts as a physical hit. Painting can therefore reveal it without resampling terrain. Tint follows the independent color stamps and never changes the negative cache. No separately authored mask is needed to describe a second floor.

Placement mode applies to all layers in the scene. Switching mode discards the old residency window. This avoids a band of overlapping owners at a height/volume boundary. Switching can move plants and incur a cold start. For a future per-region fast path, prove a column has one upward crossing, compute the same tangential jitter and interval identity and transfer exclusive ownership only once a replacement is ready. The historical XZ algorithm uses different jitter and surface corrections, so simply blending the two outputs cannot guarantee continuity.

## Limits and accounting

| Environment setting | Default | Range | Controls |
| --- | ---: | ---: | --- |
| ISOLITH_GRASS_SURFACE_PAGES | 256 | 1–2048 | Independent composed L0 page slots |
| ISOLITH_GRASS_PAGES_PER_FRAME | 12 | 1–64 | Successful page submissions and retry allowance |
| ISOLITH_GRASS_SCAN_PAGES | 10 | 1–32 | Maximum discovery radius in page widths |
| ISOLITH_GRASS_CUBES_PER_FRAME | 256 | 1–4096 | New or regenerated 256-lane groups |
| ISOLITH_GRASS_MAX_PATCHES | 262144 | 256–1048576 | Candidate lanes, rounded down to whole groups |

Each composed page occupies 143,748 bytes, or approximately 35.1 MiB for the default pool. A CPU vacancy mask costs 4 N² bytes per ready page, 16 KiB of row data for 256 pages at N = 4. The page list can describe 16,384 potential cubes in that configuration. Only 1,024 groups have candidate storage by default. Each allocated group reserves 12,288 bytes of persistent roots, 3,072 bytes of draw references, 96 bytes of visibility bits and 16 bytes of votes. Mesh layers share an additional 12,288 bytes per group of transient scratch. A frame has 48 bytes of chunk metadata and 16 bytes of vote readback per group. These are payload sizes. Driver allocation overhead, page staging, HiZ, frame resources, models and field uploads are separate. Default indexed blade geometry partitions total 80.5 MiB.

In a grass trace, `surfacePages` counts ready pages, `composed` counts this frame's density submissions, `empty` counts remembered misses across currently ready pages and `pressure` indicates that the candidate pool clipped the requested set. `cubeEvictions` includes withdrawals and rejected groups. `discoverUs` includes the CPU work of page preparation, cube planning and field tagging. Read placement and rendering GPU timings separately. In voxel mode `s0` counts active cubes, `s1` generated cubes, `s2` generated lanes, `s4` crossings, `s5` axis-owned crossings and `s6` resident physical hits. A lane may intersect several surfaces. Crossing counts can exceed lane counts.

A miss describes this deterministic sampler at this resolution. Thin features between samples can be missed, and several stacked crossings competing in one cube and lane have a single winner. The negative cache expires on eviction or republishing. Newly visited air and solid interiors admitted by a conservative broad phase consume temporary slots while feedback is in flight. Rapid travel, dense stacked geometry and large edit regions can temporarily shorten reach or leave gaps. A one-million-lane pool is not a guarantee of one million visible instances.

## Alternatives and checks

[Triangle sampling](w151-triangles.md) gives direct area weighting, but tethering roots to drawn triangles changes their positions after retessellation. Marching by raw density magnitude is unsafe on clamped compositions. Bracketed density sampling gives stable coordinates while sparse pages bound the search. A future mesher could publish conservative crossing bits for each L0 page and revision before reusing scratch. This could reduce cold rejection work. Coarse occupancy cannot safely exclude finer stacked surfaces, and sign bits alone cannot reconstruct normals or subcell positions.

Build [the standalone planner check](../tests/w151_volume.cpp) under the slot build lock using MSVC with `/std:c++17 /EHsc /O2 /Isrc`. It covers vertically stacked pages, slot remapping, delayed negative feedback, publication withdrawal, paint and terrain invalidation, eviction, pressure, the high mask bit and a 256-page all-miss fixture. Its CPU timings exercise synthetic inputs and exclude terrain composition, rendering and GPU latency.
