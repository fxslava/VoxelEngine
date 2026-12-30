# Portable meshes and solid validation

The C++17 service in `geometry/mesh.h` needs no editor, renderer, or graphics device. It accepts a file path for OBJ or an in-memory mesh for generated geometry. All import and preparation operations are transactional. Check their boolean return before registering an asset. On failure, `MeshReport::error` describes the problem and the prior destination is intact.

## Asset lifecycle

1. Set `MeshOptions::solid` for a Mesh Solid. Leave it false for a Static Mesh, including open surfaces. `importObj` applies a positive scale and optionally maps Z-up coordinates to (x, z, −y), including normal directions. A positive scale preserves winding. `prepareMesh` validates geometry already in engine coordinates.
2. On success, register the resulting mesh by its stable `id`. It includes the import intent, ordered position/index streams, normal and texture streams, and named groups. Moving the original OBJ does not change it. The ID is a content key for the engine, with no authenticity guarantee. Apply transforms to instances outside the asset.
3. Store the result of `encodeMesh` once per referenced ID in a scene, or call `saveMesh` for a reusable `.isomesh` file. Both use the same `isolith-mesh-1` JSON payload. The filename, original scale and original up-axis are informational. All geometry is embedded. On load, `decodeMesh` or `loadMesh` revalidates the mesh, recomputes bounds from referenced vertices and checks its ID. No external file lookup is required.
4. To convert a Static Mesh to a Mesh Solid, copy it and call `prepareMesh` with solid intent. Publish the resulting new ID only on success. A closed terrain extraction can use the same pipeline via `importObj`. `exportObj` emits the selected asset in engine coordinates with enough decimal digits to round-trip float positions.

OBJ parsing retains separate corner indices for normals and UVs, so attribute seams do not split the solid. Multiple objects and groups remain ordered triangle ranges. Face indices may reference previously defined attributes by positive one-based or negative relative indices. Faces with more than three corners use dominant-plane projection, simplicity checks and ear clipping. Non-planar polygons outside a relative 1e-5 tolerance, repeated boundaries and self-crossing faces require author-side triangulation. Only polygonal geometry is supported. Material and smoothing statements are skipped. The parser does not resolve external libraries.

Input budgets are 512 MiB per file, 1 MiB per OBJ line, 4,096 corners per polygon, eight million attributes per stream and eight million triangles. Highly complex polygons can hit a separate ear-search work budget. `geometry::defaultSolidTriangleLimit` sets the shared 100,000-triangle Mesh Solid default for import, preparation, embedded scene decoding and standalone loading. To impose a 65,536-triangle policy, set `MeshOptions::triangleLimit` to 65536 for import or preparation and pass 65536 as the final argument to `decodeMesh` and `loadMesh`. The asset itself cannot raise the caller's budget. The limit has no effect on Static Mesh import or streaming terrain export.

## What passes solid validation

- All indices must be valid and coordinates finite. Zero-area triangles fail either intent. Solids also reject repeated indexed triangles, boundary edges, edges with more than two faces and multiple disconnected triangle fans at a vertex.
- Sorted contiguous face and edge tables detect duplicates and link neighbors without a heap allocation per edge. A graph propagation checks whether all adjacent faces can be oriented consistently. A median-split bounding volume hierarchy prunes triangle pairs before segment/triangle and projected coplanar tests. When two bounding boxes only touch, the contact must lie in the convex hull of each triangle's vertices on the touching planes. Testing those vertex subsets skips many unnecessary tests on grid seams and planar caps. Common indexed vertices and edges are allowed. A coplanar fold across a common edge still fails. Other contact, including touching shells, is rejected. Orientation predicates use a fast double-precision filter and a rounding-error expansion for uncertain signs on float input. Compile with precise floating point.
- Distinct closed shells can be nested. A positive-X parity ray with a half-open edge rule counts crossings of the other components at a representative shell vertex. Even nesting levels enclose solid and must face outward. Odd levels enclose voids and must face inward. A translated reference origin per component reduces cancellation in the signed volume sum. Numerically ambiguous shell volume or nonpositive total volume fails.
- Explicit `weld` merges exactly equal position triples only. Explicit `orient` permits triangle order correction, including cavity shell reversal. Attributes remain attached to their corners. Neither option fills holes. Repaired triangles and welded vertices are counted in the report.

`encodeReport` gives counts, bounds, edge and fan defects, volume, repair statistics and an estimated resident byte count. The estimate includes CPU geometry streams and a 128-byte per-triangle allowance for solid acceleration. Transient import scratch, allocator overhead, device memory and scene instance data need separate measurement. Diagnostic stages stop after fatal errors, so later fields can remain zero. A Static Mesh skips the volume and triangle-intersection stages.

## Reproducing the checks

Compile `tools/test_w14_mesh.cpp` with `src/geometry/mesh.cpp` using the engine's src and json include paths. Run `test_w14_mesh.exe <new-private-directory>` to generate OBJ examples, standalone assets and `validation.json`. The tests cover the cube, UV sphere, torus, concave polygon prism, nested cavity and island, invalid inputs, explicit repair, the exact limit and an over-limit model. Each positive example is reimported with a topology and identity comparison. The report records import, preprocessing and export durations in milliseconds and maximum corresponding vertex distance.

Run `test_w14_mesh.exe --import in.obj out.isomesh report.json` for an independent solid import without repairs. To cross-check generated files with NumPy, SciPy and trimesh, run `py -3.12 -B tools/check_w14_mesh.py --closed --out checks.json model.obj another.obj`. Processing and repair are disabled. The checker preserves OBJ position indices so per-face normals do not cause false boundary edges. The checker reports topology and signed volume. For every same-stem `.isomesh` it compares oriented triangles after rounding to the engine's float precision, independent of vertex numbering or face order. This independent test does not check all triangle intersections.

## Large closed export

Run `test_w14_mesh.exe --roundtrip wide.obj <new-private-directory>` to time strict import, standalone save and reload, revalidation in memory, scene-value encoding and decoding, OBJ export and strict reimport. The caller supplies the original file from `test_w14_export`. The output directory contains `roundtrip.isomesh`, `roundtrip.obj` and `roundtrip.json`. On Windows the report includes cumulative process peaks after each stage. The scene-value stages operate on the JSON value used by the scene serializer and exclude full scene disk I/O.

The Wave 14 wide fixture passed unchanged with repairs disabled. Its SHA-256 was `de6e0f37c8fb44e17c16302eaa0b508ed9ef26108498935b38202160d306615d` before and after the checks. All three paths retained asset ID `mesh-86f22af60b64e1c6` and volume 13,824. Trimesh 5.2.6 independently confirmed one watertight, consistently oriented shell with 47,042 vertices, 94,080 triangles, no open or non-manifold edges and no degenerate triangles in both OBJ files. The standalone file was 5,432,282 bytes.

Three consecutive single-process MSVC /O2 runs on a shared workstation yielded these wall times. The import and load measurements include strict validation. Other CPU activity varied during these runs.

| Stage | Median ms | Range ms |
| --- | ---: | ---: |
| Original OBJ import | 2784.59 | 1050.05–2950.72 |
| Standalone write | 838.18 | 707.95–1382.35 |
| Standalone load | 2273.36 | 1620.56–2624.33 |
| In-memory validation | 651.84 | 603.54–688.51 |
| Embedded value encode | 83.98 | 79.23–92.25 |
| Embedded value decode | 748.66 | 727.57–829.27 |
| OBJ export | 106.09 | 82.80–154.11 |
| OBJ reimport | 1542.05 | 1241.64–2232.62 |

Reading the text files and validating them took the most time. Standalone loading holds the parsed JSON alongside geometry and validation scratch. Peak working set across these runs reached 22,167,552 bytes at initial import and 46,399,488 bytes across the complete sequence. Peak process commit was 45,912,064 bytes. These measurements cover the CPU test executable only. No graphics device or terrain field was created.
