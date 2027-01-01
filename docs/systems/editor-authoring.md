# Editor authoring and persistence

Start here for editor tool gestures, undo/redo, editing and baking terrain, scene serialization, and file import/export. For field values and vegetation effects, use [volumetric fields and vegetation](fields-vegetation.md).

## Entry points and state

| Concern | Read first |
| --- | --- |
| Input, shortcuts and modal ownership | [`EditorInputManager::sample`](../../src/editor/input/editorInput.cpp) collects ImGui state. [`CommandRegistry::registerCommand`, `ContextResolver::rank`, `EditorShortcuts::dispatch`](../../src/editor/input/editorShortcuts.cpp) implement semantic binding and priority. [`EditorShortcuts::loadProfile` and `saveProfile`](../../src/editor/input/shortcutProfiles.cpp) handle the versioned bindings. [`EditorUI::render`](../../src/editor/editorUI.cpp) supplies tool/viewport context and consumes actions. |
| Brush routing and settings | [`BrushManager::route`](../../src/editor/brushController.h) captures family and target at press and owns release or cancellation. [`SculptPalette`](../../src/editor/sculptPalette.h) owns the brush banks and modal adjustments. [`TerrainPanel::submitStroke`](../../src/editor/terrainPanel.cpp) queues the replay/programmatic path. `TerrainPanel::Impl` drives interactive picks, transaction publication, and scoped history. |
| Geometry calculation and preview | [`TerrainTool`, `TerrainDab`, `TerrainStroke`](../../src/compute/svo/terrainAuthoring.h) define the brush contract. [`stageHeight`](../../src/compute/svo/terrainHeight.cpp) and [`stageVoxel`](../../src/compute/svo/terrainVoxel.cpp) stage writes and ancestors. [terrainDispatch.cpp](../../src/compute/svo/terrainDispatch.cpp) packs backend commands, with a CPU/GPU enum ABI checked by assertions. Shader entry points are [`terrain_height_brush`](../../src/shaders/terrainHeight.hlsl) and [`terrain_voxel_brush`](../../src/shaders/terrainBrush.hlsl). |
| Scene authoring and procedural hierarchy | [`EditorScene`](../../src/editor/editorScene.cpp) owns the active `entt::registry`, selection, and procedural nodes. `findByUUID` resolves persistent entity identities. [`SceneSerializer`](../../src/scene/sceneSerializer.cpp) serializes registry data and separate entity snapshots. [`CsgTree`](../../src/compute/svo/csgTree.h), [`compileCsgProgram`](../../src/compute/svo/csgCompiler.h) and [`VoxelizeService`](../../src/editor/voxelizeService.h) bridge live procedural layers into density evaluation and bake. |
| Disk and private working state | [`editDirectory`, `openEditsIn`, `bindEditGrid`](../../src/editor/sceneEdits.h) resolve the snapshot and open its working journal. [`EditorScene::beginOpen`, `beginSave`, `acceptResult`](../../src/editor/editorScene.cpp) are the asynchronous editor entry points. `writeScene` and `validateSnapshot` implement manifest commit and verification. |
| Material and graph authoring | [`editor::material`](../../src/editor/materialRecipe.h) manages the scene material recipe. [`drawGraphPanel`, `openGraphPanel`](../../src/editor/graphPanel.cpp) are the graph editor front doors. [`generate`](../../src/graph/Graph.h) emits HLSL and [`bakePSO`](../../src/graph/Runtime.h) supplies the runtime pipeline. Use the [graph editor guide](../w17-graph-editor.md) for graph versus instance authoring. |
| Automation | [`McpTransport::pump`](../../src/editor/mcpTransport.cpp) transfers requests for editor-thread [`McpDispatcher::dispatch`](../../src/editor/mcpDispatcher.cpp). The live MCP transport pump is Native DX12 guarded. Scene operations use existing editor entry points. [`TerrainScript::tick`](../../src/editor/terrainScript.cpp) drives scripted terrain actions independently of ImGui. |

## Gesture, publication and history

```mermaid
flowchart LR
    A[Editor input and context] --> B[Semantic action]
    B --> C[Brush owner and captured target]
    C --> D[Terrain transaction]
    C --> E[Field painter]
    D --> F[Preview or committed terrain revision]
    E --> G[Revisioned field writes]
    F --> H[Geometry, collision and vegetation consumers]
    G --> I[Materials, inspection and vegetation consumers]
```

- **Enforced gesture ownership.** `ContextResolver::rank` rejects unavailable contexts and gives modal operations priority. `EditorShortcuts::dispatch` tracks held and cancelled input. `BrushManager::route` cancels when a captured target becomes incompatible or changes. Navigation may create a gap during a stroke. Pointer ownership and captured target must survive focus or dock changes until release/cancel. Verify drag-off, focus loss and modal confirmation in [test_editor_shortcuts.cpp](../../tests/suites/test_editor_shortcuts.cpp).
- **Enforced terrain transaction scope.** [`TerrainStore::Transaction::preview` and `commit`](../../src/compute/svo/terrainStore.cpp) use serialized writer access and publish consistent roots to readers. `TerrainStore::begin` can require an expected generation. A preview is visible to consumers without becoming a durable history entry. Withdrawal and commit update dependencies, and a failed dispatch must withdraw partial work. `stageHeight` and `stageVoxel` filter affected ancestors before publication.
- **Observed history domains.** [`CommandHistory::execute`, `undo`, `redo`](../../src/editor/commands/commandHistory.cpp) and [`EditorUndo`](../../src/editor/commands/editorUndo.h) handle scene structural/component commands and their stable UUID targets. `TerrainStore::undo` and `redo` manage shape edits. `Painter::undo` and `redo` manage field rows. The graph document in [graphPanel.cpp](../../src/editor/graphPanel.cpp) maintains graph history. Some voxel bakes couple scene history to a terrain entry via `Transaction::commit`'s `historyOwner`; preserve the coupling when replacing or removing a baked layer.
- **Observed backend boundaries.** `EditorDx12` and `EditorCuda` share input and terrain authoring source lists. Native-specific paths are guarded explicitly in `TerrainPanel`, `BrushManager` and `EditorScene`. New UI controls must follow the active backend's capability checks before opening a gesture or assuming a renderer consumer.

## Save and reopen

`readProcedural` resolves and validates a candidate registry and its sidecars before `acceptResult` switches the editor to the replacement. `bindEditGrid` derives the L0 pitch and world origin from scene voxel settings and rejects incompatibility with existing edits. The live provider owns a private recovery journal. Immutable scene inputs can resolve through the asset map in `openEditsIn` while writes remain private.

`writeScene` stages sidecars in `<scene stem>.layers/<snapshot UUID>/`, syncs and measures files, and writes the `voxelSnapshot` manifest (file metadata plus revisions) into a temporary JSON document. Replacing the document publishes the complete generation. The old manifest and its sidecars survive a failed replacement. Legacy `.layers` lookup applies when the manifest is absent. `editDirectory` rejects malformed snapshot identity and `validateSnapshot` rejects incomplete or mismatched content. Include scene JSON, sidecars and referenced assets when moving a private authored scene. Always reopen the saved copy to test persistence across assets, terrain and field bindings. The field library shares its implementation across copies. Keep new mutation entry points behind the file-job gate and preserve the archive lock in `Library::save`.

`SceneSerializer::entityToJson` / `entityFromJson` serve entity commands. `EditorScene::captureSnapshot` / `restoreSnapshot` preserve in-memory play state and selection. Both differ in scope from the file transaction. Test the scope touched by a new component, including reconstruction through stable UUID references.

## Import and export

- **Heightfield or top projection.** `TerrainPanel::selectImport` opens the Gaea import UI. [`TerrainImport`, `importTerrain`, `projectTerrain`](../../src/compute/svo/terrainAuthoring.h) are the entry points, implemented in [terrainImport.cpp](../../src/compute/svo/terrainImport.cpp). Specify dimensions, sample type and endian, XZ mapping, height transform, and layer ID. The import validates the raw source before atomically replacing the target and building filtered parents. Projection keeps the highest composed surface and loses nested surfaces such as caves. Test cancellation, signed/world-coordinate placement, and removal of the raw input after a save.
- **Mesh import and export.** [`GeometryPanel::importFile`, `exportSelection`, `drawTerrain`](../../src/editor/geometryPanel.cpp) select the file or sampling path. [`importObj`, `loadMesh`, `exportObj`](../../src/geometry/mesh.h) handle geometry formats. [`exportTerrainObj`](../../src/geometry/terrainExport.cpp) handles terrain export sampling. Decide whether the result is a static asset, a mesh solid, or sampled terrain before editing importer settings. The existing MCP asset importer has its own format dispatch in [`importAsset`](../../src/editor/mcpAuthor.cpp).

## Validation

| Task | Recommended check |
| --- | --- |
| New brush, smoothing, seam or failed dispatch | `ctest --test-dir <build> -R '^NativeVoxelContracts$' --output-on-failure`. See [test_terrain_height.cpp](../../tests/suites/test_terrain_height.cpp), [test_terrain_voxel.cpp](../../tests/suites/test_terrain_voxel.cpp) and [test_terrain_store.cpp](../../tests/suites/test_terrain_store.cpp). Reproduce one seam-spanning stroke with commit, cancel and undo. For device changes compare supported backend dispatchers. |
| New control, binding or tool interaction | `ctest --test-dir <build> -R '^EditorShortcuts$' --output-on-failure`. Use [test_editor_shortcuts.cpp](../../tests/suites/test_editor_shortcuts.cpp) for modal, conflict, remap and focus regression cases. |
| History or serialization | Run `NativeVoxelContracts` for native scene and undo cases. Use `SceneIdentity` and `EditorUndo` CTest selections where CUDA targets are built. See [native scene tests](../../tests/dxcompute/editorScene.cpp), [scene identity](../../tests/suites/test_scene_identity.cpp) and [undo tests](../../tests/suites/test_editor_undo.cpp). Use a private save/reopen with a real generation and a deliberately incomplete copy to verify failure handling. |
| Import or export | See [test_terrain_import.cpp](../../tests/suites/test_terrain_import.cpp) and [native geometry scene tests](../../tests/dxcompute/geometryScene.cpp). For standalone export, [NativeDX12.cmake](../../cmake/NativeDX12.cmake) declares the explicit `Geometry_export` driver and [test_w14_export.cpp](../../tools/test_w14_export.cpp) accepts a private output directory. |

See the [edit and persistence contract](../contracts/edits-persistence.md) and [spatial and page contract](../contracts/spatial-pages.md). The existing [command reference](../architecture/14-editor-commands.md) explains the shortcut profile and UI. [Clay and masks](../architecture/15-clay-and-masks.md) and [sculpt stability](../architecture/16-sculpt-stability.md) record feature-specific design and historical verification.
