# ISOLITH engineering navigation

Start with the [task map](TASK_MAP.md) for a change or symptom, or the [architecture map](ARCHITECTURE.md) for a cross-system trace. Open one subsystem page and the contract cited by the task, then verify the named source symbols in your checkout. The baseline for this map is local `develop` at `bf6b9680a7a6a49009f961d436634eb19813f417`. [Glossary](GLOSSARY.md).

| Area | Open when you need to trace |
| --- | --- |
| [Application and build](systems/application.md) | Entry points, executable and library boundaries, backend selection, boot, preferences, frame routing and shutdown. |
| [Terrain storage and streaming](systems/terrain-streaming.md) | Voxel sources, layer files, packets, sector I/O, Vista demand, toroidal windows, page residency, eviction and cache identity. |
| [Terrain geometry](systems/terrain-geometry.md) | Density composition, CSG, mesh work, Marching Cubes, replacement masks, LOD transitions and heightfield coverage. |
| [Terrain compute backends](backends/terrain-compute.md) | Native DX12 vs CUDA implementations, resources, queue ordering, staging and capability differences. |
| [Fields and vegetation](systems/fields-vegetation.md) | Volumetric masks, field formats, colormap, grass, vegetation and distribution. |
| [Editor and scene authoring](systems/editor-authoring.md) | Commands and input, sculpt and paint, undo/redo, asset and scene actions, import/export and persistence. |
| [Physics and play mode](systems/physics.md) | Jolt, terrain collision, character movement, input and cameras, plus the separate vehicle feature branch. |
| [Rendering and assets](systems/rendering.md) | Render graph, draw submission, visibility, indirect passes, shader bindings, post-processing, lighting and asset loading. |
| [Shader material graphs](systems/material-graphs.md) | Material graph authoring, node discovery, DXC, live parameters, terrain stages and shader publication. |
| [Validation and delivery](workflows/validation-release.md) | CTest selection, device runs, diagnostics, profiling, replay and portable distribution gates. |

## Shared contracts

| Contract | Use when changing |
| --- | --- |
| [Spatial identity and residency](contracts/spatial-pages.md) | Coordinates, axes, packed keys, LOD ancestry, density publication and eviction. |
| [GPU execution and resource lifetime](contracts/gpu-execution.md) | Frame ownership, fences, snapshots, queues, descriptors and backend compatibility. |
| [Edits and persistence](contracts/edits-persistence.md) | Dirty propagation, render and collision replacement, save generations and persistent formats. |

## Evidence and tools

- The [implementation baseline and open findings](decisions/baseline.md) distinguishes current source paths, unmerged branches, historical material and questions requiring further verification.
- The [older architecture pack](architecture/README.md) contains design history and detailed traces tied to earlier revisions. The [roadmap](../ARCHITECTURE_ROADMAP.md) records design intent. Check both against the cited source before carrying any claim forward.
- [Index schema and validation scope](navigation/README.md) explains how to consume the [machine index](navigation/subsystems.json) and run the [validator](../tools/validate_architecture_docs.py).
- The [navigation evaluation](navigation/EVALUATION.md) records the prompts, results and limits of the independent check.
