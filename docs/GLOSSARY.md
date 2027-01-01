# ISOLITH glossary

| Term | Meaning in this checkout |
| --- | --- |
| Chunk, cascade unit | Base-world voxel region or the equivalent region at a particular LOD. A coarse unit spans `2^lod` base chunks per axis. State the coordinate space in diagnostics. [Spatial contract](contracts/spatial-pages.md). |
| Page key, physical page, slot | Spatial or logical identity, a backing allocation, and an index into a particular cache/pool respectively. The same index in two pools names independent storage. |
| Density page, mesh block | A fixed voxel sample payload versus an allocation containing generated geometry. Their allocation budgets and readiness can diverge. |
| Sector, packet, layer | Grouping of chunks for storage/window service, encoded multi-chunk streaming unit, and a source/composition layer respectively. [Streaming](systems/terrain-streaming.md). |
| Vista | View-dependent demand and coverage selection in terrain. Other subsystems reuse Vista terminology for their own fallback representations. Check which pipeline emitted a counter. |
| Residency, readiness | A backed or reserved mapping versus a payload acknowledged as current and usable; each consumer has its own publication check. |
| Refresh, eviction, replacement | Regenerate current content, remove/cache-reclaim an allocation, or substitute finer/coarser coverage. An edit can cause a refresh while existing geometry remains drawable. |
| CSG | Constructive solid geometry instructions that contribute density. Read the evaluator/consumer for the relevant backend. [Geometry](systems/terrain-geometry.md). |
| Heightfield fallback, hybrid field | Height-based terrain representation for coverage versus a field with sampled height tiles and sparse volumetric overrides. [Geometry](systems/terrain-geometry.md), [fields](systems/fields-vegetation.md). |
| Mask, colormap, field | Spatial masks carry weights or selections; colormap carries color; an editor field is a named authoring dataset with an explicit representation. Identify the store and packing before changing a format. |
| Distribution | Vegetation placement data in authoring/renderer code. In release tooling it means a staged portable delivery or installer. |
| Revision, generation, fence | Content identity, store or publication sequence and execution progress respectively. Compare values only in their documented domain. |
| Native, CUDA | D3D12 compute and CUDA compute editor paths; both use D3D12 graphics. [Backends](backends/terrain-compute.md). |
| Shader graph, render graph | Authored typed material graph compiled to HLSL versus resource/pass dependency and recording graph in the renderer. [Material graphs](systems/material-graphs.md), [rendering](systems/rendering.md). |
| Base/delta, scene snapshot | Recovery-oriented state related to a specific base, versus the data committed with explicit scene save. [Edits and persistence](contracts/edits-persistence.md). |
| Wave, topic, slot | An integration iteration, persistent feature branch name and leased local execution workspace. [Application and build](systems/application.md). |
| Evaluation, release | Portable review delivery and production qualification/distribution scopes. [Validation and delivery](workflows/validation-release.md). |
