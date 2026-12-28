# Wave 8.3 terrain vertices

The native DX12 experiment changes terrain only. Set `ISOLITH_VERTEX_BYTES` before launch. The default 60 preserves the original control. A fresh process is required because the compute shaders, input assembler, graphics shaders and both sides of the mesh pair must agree for the entire lifetime of the resources. Asset meshes, scene data, collision extraction and CUDA retain their original formats.

## What survives the draw

The [control layout](../src/renderer/vertex.h) matches the structured buffer in [computeMesh.hlsl](../src/shaders/computeMesh.hlsl). Both ordinary cells and LOD face caps use `emitCell`. `CopySurvivors` moves body vertices, either as structures or raw 16-byte spans with a DWORD tail. The raw path scales all addresses and lengths by the selected stride. Ranges, scan results, capacities and draws are still in vertices.

| Byte | Field | Producer and precision | Consumers and decisions |
|---:|---|---|---|
| 0 | Position, float3 | LOD grid origin plus fractional MC edge intersection. Caps project onto a face plane. | [G-buffer](../src/shaders/voxel_shell.hlsl), [sun depth](../src/shaders/caster.hlsl) and [GI](../src/shaders/probeCapture.hlsl) all transform this position using the per-LOD model. Keep all 32 bits of each component across all 11 LODs. |
| 12 | Color, float4 | Constant white | Vertex shader forwards RGB. Surface shader uses material textures, fixed albedo or draw debug tint. Alpha is unused. Substitute white in the vertex shader below 48 bytes. |
| 28 | UV, float2 | Dominant plane projection divided by 32 | Surface lookup uses world XZ, world origin, grid dimensions and voxel pitch. No current terrain pass consumes these UVs. Drop below 32 bytes. |
| 36 | Geometric normal, float3 | Normalized triangle cross product repeated three times | G-buffer shading and normal detail, GI projection and surface orientation. Full precision through 24 bytes. Optional angular approximation at 16. Shadow map rasterization uses positions only. Receiver normal bias can still change with a different normal. |
| 48 | Tangent, float3 | Orthogonalize X or Y against the face normal and normalize | No current terrain shader consumes the stored tangent. Remove first. |

[IndirectVoxelPass](../src/renderer/passes/indirectVoxelPass.cpp) passes one layout to solid, wireframe, blend, shadow and probe pipelines. The static mesh PSOs keep their own layout. Velocity uses current and previous position transforms. Page feedback, world probes, raster LOD tagging and classification diagnostics use world position, page metadata or indirect draws. They require no extra vertex attributes. Geometry cache metrics now report the vertex view's byte size and capacity, with zero before publication. The view covers one available half. The startup log reports both physical resource widths.

## Capacity controls

`ISOLITH_VERTEX_EQUAL_DETAIL=1` (default) prices admission at 60 bytes and shrinks both allocations. For `=0`, each half uses its available MiB for as many complete vertices as fit. [Capacity](../src/core/terrainVertex.h) is capped by the 32-bit D3D12 view size and recalculated at resize. No change to queue waits, retirement fences, ownership or page revision gates. A fixed capacity cannot guarantee identical feedback histories. Compare actual page histories before interpreting a timing difference.

The following are analytical estimates for a 512 MiB pair. Equal-detail holds 4,473,924 vertices per half. The last column rescales 21.25 decimal GB of reference Canyon survivor payload at the exact same copy count. It excludes read traffic, cap regeneration, caches and driver padding.

| Stride | FP32 fields retained | Pair MiB at equal detail | Vertices per half at equal budget | Survivor payload GB |
|---:|---|---:|---:|---:|
| 60 | All | 512.00 | 4,473,924 | 21.25 |
| 48 | Position, color, UV, normal | 409.60 | 5,592,405 | 17.00 |
| 32 | Position, UV, normal | 273.07 | 8,388,608 | 11.33 |
| 24 | Position, normal | 204.80 | 11,184,810 | 8.50 |
| 16 | Position, plus encoded normal | 136.53 | 16,777,216 | 5.67 |

With 24 bytes, there is no position decode, normal decode or additional vertex load. This is the lowest-risk compact candidate. With 16 bytes, the producer folds the unit normal onto the octahedron once per triangle, rounds X and Y to signed 15-bit coordinates biased by 16,383, then stores the exact GI projection axis in the upper two bits. Axis 3 denotes a zero normal. The G-buffer and probe vertex shaders unfold and normalize. The axis field protects GI's tie break near the projection diagonals. Quantization can still change probe height rejection near 0.01, cell selection through packed plane offsets, normals near 8-bit rounding thresholds, and lighting. Keep this variant experimental.

### Why preserve positions and triangle lists

- Chunk-local 16-bit integers would introduce a grid of about 32/65,535 cells per step, with different world scales across LODs. Exact face endpoints alone do not preserve tangential positions or a shared parent intersection. The current indirect command carries no page base in its root constants. A safe trial needs shared edge rounding, a page transform and world-scale seam validation. This experiment retains the existing grid arithmetic including its existing large-coordinate limits.
- Separate 12-byte position and normal streams could reduce shadow fetch pressure. They need additional SRV/UAV bindings, synchronized lifetimes, two independent survivor streams and matching index ranges. The actual savings depend on vertex fetch and cache hardware.
- Sharing edge positions conflicts with per-triangle normals, dominant GI projections and flat cap faces. An index buffer alone cannot encode discontinuous normals at one point. Primitive attributes, extra lookup or reconstructed normals would change the raster contract. A compact triangle list avoids additional index generation and indirect draw changes.

## Verification

Run `MeshGpuTests` under the slot lock with `ISOLITH_COPY_WORDS=1` for raw copy and `0` for structured copy. The test visits all five strides. It checks ordered MC positions against the CUDA case table, cap orientation and planes, a hidden body reappearing, slot replacement, exact-fit and pressure fallback, deferred recovery, LOD transitions and stationary reuse. Three submissions compare drawn position bits, full-precision normals and projection axes against the 60-byte control, allowing less than 0.0002 unit-vector distance for octahedral normals. These checks cover compute buffers. They cannot establish final shaded equality.

After locked `vg821_run.py` captures using `full` and `--shots`, compare a pair outside all hardware runs. Python requires Pillow for paired screenshots.

~~~powershell
python -B tools/vg83_vertices.py "$out/control/Height" "$out/v24/Height" -o "$out/comparison.json"
~~~

The reducer compares ordered page keys, revisions, jobs, body and draw counts, and validity. A matched tick does not prove equal cap masks or vertex contents. Raster LOD histograms provide a further aggregate check. PNG comparisons include temporal history. The render pass time includes enabled shadow and GI capture. It cannot isolate decoder ALU or vertex fetch. Compare matched tick stage times and full replay time separately. Time rates use logical payload and elapsed GPU intervals. No occupancy, memory-controller bandwidth or physical allocation beyond resource widths is inferred.
