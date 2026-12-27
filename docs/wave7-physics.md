# Wave 7 terrain collision

The starting point is local develop `b3a13d6367fd525dc7e6e7fc6945c6897b2c7756`. It includes Vista `39a2188`, CUDA residency `ad7490e` and material persistence `ade1479`.

## Initial CPU implementation

Both build configurations can now link the existing double-precision Jolt 5.5.0 library. It remains a private static dependency of `engine_physics`. No Jolt DLL or CUDA runtime is required for the native DX12 physics tests. Keep the upstream license with redistributions. The editor's existing Play mode ground plane cannot serve as cave terrain. The contact test explicitly disables it.

The grid is Y-up in metres. A page is identified by signed x, y and z coordinates in its own cascade and a level. The world origin is the authored minimum. Each edge covers 32 cells of pitch `basePitch * 2^lod`, clipped at the authored maximum. On the 2,000 m, 128-page mountain grid, L0 through L10 spacing in metres is 0.48828125, 0.9765625, 1.953125, 3.90625, 7.8125, 15.625, 31.25, 62.5, 125, 250 and 500.

`planTerrainDemand` considers up to 32 swept body boxes. A nearest-first traversal refines near a body through L4 within 200 m and doubles spacing each time distance grows by sqrt(2). L2 or L3 contact refinement is optional. The initial reach is 1,600 m. The traversal bounds its own work as well as output. An exhausted plan leaves unresolved coverage. Neither an empty request queue nor zero emitted triangles proves traversable space.

`TerrainPublication` owns at most 512 page records and eight outstanding requests. A fixed-step owner may attempt four current installations per step. Every request carries its scene epoch, page, footprint revision and unique generation. Withdrawn jobs retain their slot until drained. An uncertain addition guards entry immediately. A removal can retain its prior obstruction until fresh coverage arrives. Publication rechecks each ticket before invoking the installer.

Build and run `TerrainPhysicsTests` with CUDA both ON and OFF. The integration test plans a page, installs a translated triangle floor, steps a sphere to rest, rejects a cancelled removal, then releases the floor and explicitly wakes the sphere. The test uses a synthetic mesh. It does not exercise the GPU or editor camera.

## Remaining integration

The scene owner must pin immutable authoring input and preserve its lifetime through completion. Keep the preview-aware local terrain stamps, edit overrides and procedural revision separate from the durable save generation. Include the halo and mixed-level neighbors in the footprint. Validate publication against the current source under its publication guard. Submitters must never use render slots, Vista demand or visibility as input.

The DX12 authoring sampler waits on its fence. The collision path needs private, bounded, polled DX12 and CUDA readbacks, independent of the frame path. GPU production, worker cooking, family replacement, physical seam checks, motion clamps, swept camera controls, dynamic-body wakeups and end-to-end cave qualification are pending. Host tests establish only the initial CPU contracts.
