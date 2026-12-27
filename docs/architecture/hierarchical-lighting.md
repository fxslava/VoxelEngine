# ISOLITH Wave 8 lighting

## Frame and ownership

The 0.7.1 render path already had a five-target G-buffer, a half-float scene color, GGX and Smith terms, temporal antialiasing and an ACES-style display transform. The terrain path skewed a fixed light vector and mixed in a fixed hemisphere gradient. It had no world-space blocker or radiance field. Both geometry extractors already publish triangle positions and flat normals in the same DX12 vertex layout.

The hybrid pipeline now gives IndirectVoxelPass and LightingPass a shared TerrainLighting owner per pipeline. The editor snapshots scene settings once per render. LightingData is the b3 contract in renderContracts.h and common.hlsli. The order on the direct queue is as follows.

1. Rasterize the G-buffer normally. The camera world position target still drives material and Vista feedback. Reconstruct the local surface plane from valid position neighbours and apply tangent-plane relief after virtual material resolution. Use the geometric normal for receiver offsets.
2. While the terrain packet and indirect arguments are still bound for drawing, render the shadow depth atlas and capture a bounded local surface volume. Both reuse world transforms from the geometry pass. CUDA cached runs and the indexed smooth fallback use the same shaders as native DX12 ranges.
3. Run unchanged virtual material demand and decode. The pool and table read states cover compute and pixel access. Probe hits use the same resident trilinear material decoder, without issuing feedback or requesting pages. Missing material footprints fall through the existing coarser levels or use its neutral fallback.
4. Update scheduled probes before the fullscreen draw. Shade direct GGX, coat, transmission, point lights and emission separately from diffuse sky and one-bounce reflection. The indirect-only diagnostic isolates reflected radiance. Combined includes sky visibility and distant aerial perspective. Keep HDR through TAA and apply exposure in stops, the chosen display curve and gamma 2.2 at output.

The private depth and transport resources outlive graph transients. Barriers and timestamp scopes are explicit in the two pass callbacks. Uploads, query resolves, counts and retired allocations use the renderer's frame ring. Results are mapped only on reuse of an already fenced frame. Updates and queries are ordered on one queue. No asynchronous CPU mesh reads, acceleration structure build, hardware ray tracing or CUDA light resources are required.

## Sun visibility

The light vector points towards the source. Azimuth rotates from +X towards +Z. Positive Y is up. Temperature uses three Planck samples normalized to 6500 K. Intensity is an artistic linear scale. sunVisibility in sun.hlsli isolates receivers from the physical atlas layout.

Four default spherical splits end at 30, 120, 500 and 2000 m. Camera-centered orthographic light projections enclose each sphere with 2% padding and snap the light-space XY center to a texel. Spheres trade resolution for rotation stability. Orthographic clipping rejects casters outside the extruded light volume. Scissors and clamped taps isolate atlas quadrants. Bias moves receivers along the light vector and along the geometric normal according to slope, in world units per texel. The final 12% of each split blends into the next or fades to unshadowed lighting. There is a hard comparison and bilinearly weighted 3 × 3 or 5 × 5 PCF.

Vista selects spatial coverage independently of the camera frustum. The shadow pass replays that cover, including behind-eye geometry. It never writes a PageID, marks a page visible, queues a request or advances a geometry generation. This leaves scheduling, authoring, CUDA residency, sculpting and physics ownership unchanged. The cost is vertex processing of the full cover for each split. A delayed or missing caster outside the resident cover cannot block light. Additional shadow interest would need separate low-priority admission and explicit geometry completeness information. This version does not request it. Conventional depth maps are the only shadow implementation.

## Transport

The reference is [Majercik et al., Dynamic Diffuse Global Illumination with Ray-Traced Irradiance Fields, JCGT 2019](https://jcgt.org/published/0008/02/01/). This implementation uses visibility moments and directional probe integration with a different traversal and storage layout.

* Direct density traversal would require a separately synchronized page table and a shared mixed-LOD boundary sampler. Density bytes encode occupancy and interpolation, so stepping by their magnitude is unsafe. Per-probe cube captures would multiply geometry passes by six times the budget. Instead, rasterize the emitted surface triangles once per active GI frame, including off-camera surfaces. Each flat triangle projects on its dominant plane at two samples per cell axis. Atomic writes resolve quantized geometric normals and subcell plane offsets. This yields a bounded shell representation, with a second XZ plane recording the highest upward-facing witness.
* The 256³ grid follows the eye in whole cells. Cell size is half the effective finest pitch. Each updated world-space probe traces 64 rotating Fibonacci directions by advancing one cell boundary at a time. A hit evaluates the oriented surface, sun visibility, Lambertian reflectance and emission. Sky is a separate directional channel. A ray that misses needs an upward direction and a positive exterior height witness below it to receive sky. An unobserved column contributes no sky. This heuristic does not certify complete geometry along a ray. Thin features below the raster pitch and missing geometry during streaming remain risks.
* A probe in a surface cell moves along its normal by at most 45% of its spacing. Reject unresolved intersections, insufficient known directions and excessive backface hits. Each 256-byte record holds six cosine-convolved RGB plus sky lobes, 24 packed distance moment pairs, relocated position, generation, validity, update frame and reserved space. Six signed axes permit three positive weighted fetches using squared normal components. Low-order spherical harmonics would use few coefficients but can ring across strong contrasts. Octahedral maps offer finer directionality at higher filtering and border cost. The six lobes and separate cubical visibility bins are a compact compromise.
* Each trilinear tap crosses page boundaries independently, checks address, generation, initialized bit and GPU validity, then weights by normal alignment and cubed variance bound. A short segment check rejects intervening observed planes. Fine levels fade into coarser support. Probe confidence decreases near the outer boundary. For distant terrain the renderer uses analytic sky and drops the local bounce. A measured open column provides sky support where local interpolation is weak. Sky never contributes to the isolated diffuse bounce diagnostic.
* The temporal history parameter bounds retention. Large radiance changes reduce it to follow delayed geometry. Geometric invalidation withdraws touched records, while neighbouring and radiometric refreshes keep previous results until a replacement is ready. See [residency and scheduling](../wave8-probes.md) for directory addressing, regional stamps and work quotas.

## Resource costs and limits

| Allocation | Default live payload |
| --- | ---: |
| 4096² D32 shadow atlas | 64 MiB |
| 256³ R32 local surface volume plus 256² columns | 64.25 MiB |
| Probe atlas | 16 MiB, configurable from 1 to 32 MiB |
| Per buffered frame | 64 KiB table, 64 KiB jobs, 8 KiB reduction, 8 KiB readback and 64 B timestamps |

The three large payloads total 144.25 MiB. Driver alignment, frame constants and descriptors are additional. Resolution or budget changes can temporarily retain a previous allocation per in-flight frame. One cascade allocates one tile. Two through four allocate a square of four tiles. An ultra four-cascade configuration consumes 256 MiB of depth. Counters separate GPU-accepted probes from submitted probes and jobs still pending. Queue completion measures first replacement submission. Temporal convergence and delayed geometry are measured separately in the gallery.

The implementation targets terrain and its live, sculpted and baked voxel forms. Arbitrary imported mesh casters, second bounces, specular GI and point-light shadows are outside this pipeline. A changing mesh can arrive after the initial invalidation sweep. Strong contrast and coarse spacing can expose the grid, particularly in tight corners. The tests use one RTX 5070 and cannot establish cross-vendor performance.
