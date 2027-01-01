# Runtime architecture

This map describes the implementation at the [audited baseline](decisions/baseline.md). Use the [task map](TASK_MAP.md) to trace a single behavior.

```mermaid
flowchart LR
    Entry[ISOLITH launcher] --> Native[Native DX12 editor]
    Entry --> Cuda[CUDA editor when available]
    Native --> Editor[Editor frame and scene]
    Cuda --> Editor
    Editor --> Author[Authoring state and revisioned edits]
    Author --> Density[Terrain sources and density]
    Density --> View[View demand, residency and meshing]
    Density --> Contact[Collision demand and triangle publication]
    View --> Render[D3D12 render graph and viewport]
    Author --> Materials[Fields, vegetation and material bindings]
    Materials --> Render
    Contact --> Physics[Jolt world]
    Physics --> Editor
    Author --> Save[Scene manifest and immutable payloads]
```

## Runtime boundaries

| Boundary | Ownership and handoff |
| --- | --- |
| Application | The shipping launcher chooses the backend executable. Both editor paths enter the shared `EditorApp`. The legacy engine and standalone compute harness have separate entry points. [Application and build](systems/application.md). |
| Scene and user input | `EditorApp` routes command, tool and camera input and sequences rendering and simulation. `EditorScene` owns the authoring view. Editor commands retain undoable changes; terrain and field payloads have their own storage and revisions. [Editor and scene authoring](systems/editor-authoring.md). |
| Density and geometry | CPU state describes the scene source, requests and physical mappings. The native editor and CUDA path have distinct execution and residency machinery. Voxel sources and edits supply density to bounded jobs which produce drawable geometry. Visibility and readiness select what can replace current coverage. [Streaming](systems/terrain-streaming.md), [geometry](systems/terrain-geometry.md), [backends](backends/terrain-compute.md). |
| Material and vegetation | World-space masks, colors, fields and material parameters influence surface appearance and placement. Several of these products have independent storage, revision and residency paths. Terrain mesh refresh and dependent field or vegetation refresh are separate handoffs. [Fields and vegetation](systems/fields-vegetation.md), [shader material graphs](systems/material-graphs.md). |
| Graphics | The renderer owns D3D12 frame recording, the graph and render targets. The graph records passes in registration order using declared inputs and outputs for resource transitions. RHI owns queue submission, resource state tracking and descriptor/resource allocation. [Rendering and assets](systems/rendering.md). |
| Physics | Terrain Contact has its own demand, density sampling, publication and Jolt world. It supplies editor camera contact. CUDA editor Play runs a separate Jolt world for rigid bodies. [Physics and play mode](systems/physics.md). |
| Persistence | Scene JSON commits references to a captured state. Baked and GPU-resident products have distinct data lifetimes. Runtime residency and pending GPU commands are not serialized as authoring truth. [Edits and persistence](contracts/edits-persistence.md). |

## Follow a frame or edit

1. Follow [`EditorApp::run`](../src/editor/editorApp.cpp) for boot/interactive branching, frame input, simulation decisions, fence values, render, and present. Switch to [`EditorRenderer`](../src/editor/editorRenderer.cpp) for graph recording and submission. A CUDA simulation fence is meaningful only along its signal path. [GPU execution](contracts/gpu-execution.md).
2. Follow the [world bindings](../src/editor/dx12EditorWorld.h) and [CUDA world](../src/editor/editorVoxelWorld.h) for backend-specific terrain composition and scheduling. Use the [spatial contract](contracts/spatial-pages.md) when tracing from position to source page, decoded slot or draw key.
3. Follow [`VoxelDataProvider`](../src/compute/svo/voxelDataProvider.h) and [`TerrainStore`](../src/compute/svo/terrainStore.h) to distinguish legacy density edits from revisioned terrain layers. Track dirtiness through the visible renderer, field/vegetation consumers and collision tickets as applicable. [Edits and persistence](contracts/edits-persistence.md).
4. Follow [`EditorScene::beginSave`](../src/editor/editorScene.cpp) through its captured revisions and manifest publication when diagnosing reopen, recovery or save races. [Validation and delivery](workflows/validation-release.md) routes device evidence and headless checks.
