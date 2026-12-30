# Terrain OBJ extraction

## Calling the service

Use `geometry/terrainExport.h` from C++17. Capture `dxcompute::captureSampler` on the scene thread with terrain and procedural composition enabled. Give one worker exclusive use of that sampler and hold its provider alive until completion. The scene owner must freeze the revision or return false from the progress callback if provider generation, terrain view generation or the scene changes. The worker performs blocking reads at the selected cascade. No rendering, camera, Vista, texture, mask or feedback API participates.

Set `TerrainExportOptions::bounds` to an explicit `core::fields::WorldBounds` or to the current `core::fields::overlay().box.bounds`. Inspection inversion affects preview only. The region is intersected with the world extent. Omitting bounds selects the complete world. Local coordinates subtract the requested lower corner before applying a positive scale. The default Y-up convention preserves the engine coordinates. Z-up writes (x, −z, y). FlipZ writes (x, y, −z) and reverses the winding. Positions use absolute OBJ indices, with one geometric normal per triangle. Closed mode always shares coincident vertices. Surface mode can disable welding.

`estimateTerrain` reports exact cell and chunk counts. Its file size assumes one sheet over XZ, with extra walls in closed mode. Caves, vertical ledges, intricate cut planes and long decimal coordinates change the result. Progress includes actual streamed bytes. The destination directory must exist. A private sibling directory holds the temporary OBJ and binary seam data. Replacement occurs only after success, including the final callback and output close. An empty surface, failed read or cancellation preserves the previous destination.

## Extraction and numerical conventions

1. Visit disjoint 32³ cell blocks. Read each scalar from its owning 32³ sample page. Positive neighbors supply the high planes, edges and corner, with exterior air at the end of the cascade as in collision sampling. A 32-page CPU cache bounds density storage at 1 MiB plus one zero page. Failed reads abort the job.
2. Split each cube along the same six Freudenthal tetrahedra. This fixes a unique diagonal on every shared square, including ambiguous alternating-sign cases. Use the renderer's solid test of density greater than 127 and its linear edge interpolation. Samples exactly at 127 move one eighth of a density unit toward air to avoid a collapsed fan at a lattice vertex. The largest displacement along such an edge is one ninth of its length when the other sample equals 128. Interior diagonal interpolation can differ from GPU marching cubes and preserves the selected cascade's finite resolution.
3. Intersect each tetrahedron with the six exact clipping planes. Its edges are axis-aligned or equal-coordinate diagonals, so an axis cut can assign the cut value directly to every changing coordinate. Evaluate the affine field in barycentric coordinates on the resulting faces. The positive part of an exterior face forms a cap. Sign transitions on the same edges form the terrain contour. No interior tetrahedron face is emitted. Sorting transition points in the dominant projection and orienting toward decreasing density gives outward winding, including cavity walls. Surface Only emits the contour without caps.
4. Use grid coordinates as exact weld keys. Adjacent tetrahedra calculate intersections from the air endpoint toward solid in both directions. Each chunk keeps only its own active index map. A disk-backed offset table and border records allow the next chunk to inherit indices from all previously processed touching neighbors. Memory stays bounded independently of the size of the active sheet. Seam scratch space scales with border intersections.
5. For a Mesh Solid, pass the finished closed OBJ through strict mesh validation. Ordinary OBJ output has no solid triangle limit. Extremely small features at large coordinates may collapse when a consumer converts the doubles to float. Prefer local coordinates. If a box grazes a saddle creating a point contact, move the plane slightly and revalidate. No repair or hole closing occurs during export.

## CPU checks

Compile `tools/test_w14_export.cpp` together with `src/geometry/terrainExport.cpp` using SDK DirectXMath, the project source include path and EnTT headers. Pass a dedicated output directory. The test samples synthetic fields and checks OBJ references, geometric normals, triangle orientation, unique positions, opposed shared edges, volume, cancellation and preservation of an existing destination.

Independent checks used Trimesh 5.2.6 with `trimesh.load_mesh(path, process=False, maintain_order=True)` so no automatic weld could conceal a broken seam. All thirteen closed outputs had consistent winding and zero open edges. The three Surface Only outputs remained open. The C++ Mesh Solid importer accepted all twelve closed cases under its default limit, including two shells with one cavity and a separate seven-component lattice. It rejected the 94,080-triangle file at the limit check.

| Synthetic result | Triangles | Positions | Enclosed volume |
| --- | ---: | ---: | ---: |
| Fractional 8 × 8 × 8 solid box | 3,660 | 1,832 | 512 |
| Horizontal cut through that box | 2,400 | 1,202 | 240 |
| Same cut at twice the scale with reflected Z | 764 | 384 | 1,920 |
| Cavity inside the box | 4,020 | 2,014 | 487.08814 |
| Region smaller than one voxel | 24 | 14 | 0.046875 |
| Slab spanning 32 chunks | 94,080 | 47,042 | 13,824 |

The standalone Release test streamed the slab at 13.3–28.9 MB/s on a busy workstation across two runs. These are CPU fixture timings. Production throughput also depends on storage and device sampling.
