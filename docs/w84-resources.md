# Wave 8.4 DX12 resource and shader audit

## Collecting a frame

Set **ISOLITH_RESOURCE_TRACE** in the editor process to an absolute, new `resources.tsv` under the leased run folder. **ISOLITH_RESOURCE_FRAME** selects the one-based successful graph compilation, default 48. Run visual and timing experiments separately. The census inspects CPU-side descriptors and allocations, takes no GPU timestamps and inserts no GPU fence. It attaches a private lifetime tag to native resources, with no reference back to the resource. The live snapshot includes free pooled targets, retired resources still held behind fences, and inactive ring slots. Creation time is the number of completed graph compilations at registration. Capture after warmup since shadow and GI allocations are lazy and can occur during execution.

```powershell
py -3.12 tools/w84_resources.py "$run/resources.tsv"
```

* `resources.csv` lists each tracked live native allocation once. The ID is process-local. Graph names can differ from allocation names. Depth backing is R32_TYPELESS with a D32_FLOAT DSV. Buffer width is bytes. `allocation_bytes` is the D3D12MA allocation size, or the adapter's `GetResourceAllocationInfo` requirement for committed/external resources. Heap slack, driver residency, shared UMA budget, executable code, descriptors, query heaps, vendor-internal resources and CPU memory are outside this metric. Swap-chain size is an allocation requirement estimate.
* `resources.passes.csv` lists all declared resource uses by pass order, including clears, copies and transition-only outputs. Imported resources and persistent histories are separate from pooled transients. The manual columns in the allocation inventory document potential owners and uses outside graph declarations. A ring member can be idle and a capture can be skipped. A zero graph estimate on a manual resource means unmodeled traffic.
* `resources.json` separates tracked allocation, active graph, and pooled transient bytes. `transient_simultaneous_bytes` is the peak sum for overlapping inclusive first-use through last-use intervals within that graph. It gives an optimistic lower bound on space for aliasing these declared intervals, ignoring heap flags, alignment, alias barriers and out-of-graph references. The current manager acquires all transients before execution and returns them together after recording. It reuses matching descriptors and retires old resources behind a queue fence. Resizing can flush the device. Memory saved by aliasing generally does not save texture samples.
* `resources.depth.csv` tests forward D32 quantization at the editor default 0.1–5000 m lens. For actual matched captures, enable `ISOLITH_DEPTH_CAPTURE=1` with `--capture-dir`. Each scene PNG gets a `.depth` suffix containing row-major little-endian FP32 depth at the scene dimensions. Background clear is 1. Compare exact bits, the coverage mask and near/far error independently. Capture reads back both images and uses a flush. Exclude capture runs from performance comparisons.

### Logical traffic model

The ledger assigns one complete resource payload per declared read, write or clear. This measures the cost of a full sweep. It does not account for actual coverage, multiple raster passes within one graph node, overdraw, texture compression, fast clears, locality, cache hits, blend destination loads or partial writes. Sparse overlays can touch far fewer pixels and repeatedly sampled kernels can issue many more loads. The ledger adjusts known feedback and histogram subsampling, accepted TAA history, bilateral AO and HDR pyramid taps. Filtered sample *returns* count once per tap. Dynamic probe traces, shader conditionals and other indirect accesses remain separate. This is a relative model in logical bytes per frame, neither a hardware bandwidth measurement nor an upper or lower bound on memory traffic.

At 1280×720, each four-byte lane costs 3.516 MiB per full sweep. Physical totals depend on the adapter. Use the census for those numbers.

| Surface | Format | B/pixel | MiB | Principal uses |
|---|---|---:|---:|---|
| Albedo + metal | RGBA8 UNORM | 4 | 3.516 | Mesh/terrain → lighting and debug |
| Normal + roughness | RGBA8 UNORM | 4 | 3.516 | Mesh/terrain → lighting, AO, debug |
| Emission + AO | RGBA8 UNORM | 4 | 3.516 | Mesh/terrain → lighting and debug |
| World XYZ + marker | RGBA32F | 16 | 14.063 | Mesh/terrain → Vista, materials, AO, lighting, temporal validation and picking |
| Velocity | RG16F | 4 | 3.516 | Mesh/terrain → TAA and velocity diagnostic |
| MainDepth | D32F | 4 | 3.516 | Depth test → overlays |
| SceneColor | RGBA16F | 8 | 7.031 | Lighting → metering, overlays, TAA and HDR pipeline |
| TAA history per slot | RGBA16F | 8 | 7.031 | Prior radiance + range → next temporal solve and output |
| EditorSceneTarget | RGBA8 UNORM | 4 | 3.516 | Tonemap → ImGui SRV, optional PNG |

The five colors total 28.125 MiB. Clearing these plus depth represents 31.641 MiB. Dynamic scene content needs the coverage marker and depth clears. The full-screen lighting and tonemap triangles each overwrite their destination with no depth test. Testing clear elision there is low-risk if the PSO covers every destination and never discards. Their combined modeled clear cost is 10.547 MiB, potentially much lower after fast clear. The editor consumes its offscreen image as an ImGui texture. Output handoff is a transition with no full-resolution copy. Normal frames do not perform screenshot copies.

### Why retain accurate world positions

For standard LH perspective, depth = f/(f−n) − fn/((f−n)z). Even **exact** inverse arithmetic on a rounded D32 sample has the following view-space errors.

| z (m) | Absolute error (m) | Adjacent D32 spacing in z (m) |
|---:|---:|---:|
| 1 | 0.00000024 | 0.00000060 |
| 100 | 0.0000031 | 0.00596 |
| 500 | 0.0061 | 0.149 |
| 1,000 | 0.122 | 0.597 |
| 2,500 | 1.671 | 3.726 |
| 4,000 | 1.070 | 9.554 |

These synthetic distances isolate rounding alone. Camera rotation, adding a large origin and FP32 inverse operations can further perturb the point. Inverse projection must use pixel centers and the same jitter added to projection row 2 in `indirectVoxelPass.cpp`. Omitting it moves a sample transversely by jitter × distance / focal scale. World alpha encodes sky, ordinary geometry and terrain. A depth-only buffer loses that distinction and cannot reproduce the linearly sampled position/marker ring used to reject silhouette wedges. A sub-voxel shift may change chunk flooring near a boundary, select another mixed-LOD material brick, or move a receiver relative to contact bias. Keep authoritative positions for Vista, editing, brush tests, normals and receiver-plane evaluation. A future alternative could store camera-relative linear FP32 distance plus explicit coverage and evaluate all consumers against matched ground truth. RGBA16F absolute positions have metre-scale spacing beyond 2 km. Compact normals already use 8-bit components and share roughness. Octahedral packing changes the error distribution and filtering, and needs another lane for roughness. Dropping emission/AO or albedo/metal breaks ordinary meshes, diagnostic modes and the virtual-material fallback.

## Deferred and postprocessing costs

* **Lighting** in `src/shaders/lighting.hlsl` combines material resolve, GGX and coat, receiver-plane PCF, indirect probe interpolation, atmospheric perspective, height fog and shafts. Velocity is only sampled for the velocity view. The source fetches three RGBA8 samples before testing the world marker, then point-loads normal again for virtual terrain. Moving non-terrain reads behind the sky/material branch is a candidate for exact equivalence with retained filter modes. Check generated shader and timing since the compiler can already sink loads. Sky still needs its own atmospheric integration.
* **Virtual material** feedback reads every world pixel when enabled. The ordinary Vista read selects one jittered sample per 8×8 tile. `w6Resolve` tries a complete eight-tap footprint, potentially two levels plus fallback lookups. Each successful level reads eight 16-byte payloads and linearizes color before interpolation. Hash bucket probes, boundary lookups and missing levels are variable. The fitted normal uses eight bilinear world-position taps. At full coverage this alone represents 112.5 MiB of sample returns, outside the ledger's center-pixel cost. Removing the fit changes shading. The roughness-driven microfacet function also evaluates three 3D noise octaves.
* **GI and shadows** bypass graph declarations. The D32 atlas is one tile or a 2×2 square even for two cascades. At two 512² tiles, the full clear covers 4 MiB and the occupied tiles total 2 MiB. The capture clear writes 4G²(G+1) bytes, 8.063 MiB at G=128 and 64.25 MiB at G=256. The extra XZ plane tracks upward-facing blockers at any height. Probe gather searches at most four levels × eight neighbors, stopping at high coverage. It fetches generation, offsets, moments, up to 47 intervening cell tests and three 16-byte irradiance coefficients per accepted neighbor. Blindly caching across edits or coarsening visibility risks light leaks.
* **Atmosphere and fog** share one full-resolution loop in `atmosphere.hlsli`. Fog without shafts uses eight intervals, clear atmospheric haze alone one, shafts use the configured count, and opaque paths terminate early. Steps can query four column heights plus shadow visibility. Even sky rays carry near-field media. The camera column is constant within a frame. Half-resolution integration needs depth/normal-aware upsampling, sky separation, cut and disocclusion rejection, and regional invalidation after edits. Treat it as a separate quality experiment.
* **GTAO** already uses four R32F depth levels, optional half-width/height R16F horizon evaluation and full-resolution joint bilateral R16F reconstruction. Horizon work is up to twice slices × steps per valid representative plus center samples. The 3×3 filter reads up to nine depth, normal and AO triples per covered pixel. The existing soft far-weighted reduction is unsuitable as conservative Hi-Z proof. A separate farthest-depth chain would have to propagate uncovered samples and handle temporal holes.
* **Bloom** is RGBA16F. Each reduction uses 13 bilinear taps with robust first-level weighting. Each ascent uses nine taps and a finer-level read except the final upsample. Integrated preview already caps the level count and defaults to a half-sized final texture. RGB-only formats can reduce storage if precision, UAV support and highlight behavior pass review.
* **TAA** stores previous range in alpha, rejects invalid reprojected coverage and clips history against eight neighbors. An 8×8 group could share a 10×10 tile of HDR samples, but needs synchronization even for edge lanes and may lose on high rejection rates. **Exposure** samples one HDR alpha per 4×4 block and reduces a fixed 64×576 R32F histogram into two alternating 65×1 RGBA16F eye-state surfaces. Lighting alpha deliberately excludes the camera lamp. **Tonemap** already combines gain, bloom, curve and gamma. Fusing these across TAA or metering would alter ordering or history. Reducing sampling, reusing stale illumination or lowering precision requires separate visual and temporal validation.
