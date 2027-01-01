# Physics, terrain contact and play

The shared physics library wraps Jolt body creation, gravity, stepping and collision queries. The editor has two distinct uses at the [audited baseline](../decisions/baseline.md). Terrain Contact constrains the viewport camera against streamed terrain in its own Jolt world. CUDA editor Play runs authored rigid bodies in a separate world with a default ground plane. Native driver Play and vehicle simulation are wave 19 branch features.

## Source map

| Code | Read for |
| --- | --- |
| [Physics engine](../../src/physics/physicsEngine.cpp), [physics types](../../src/physics/physicsTypes.h) | `PhysicsEngine::initialize`, `createBody`, `step`, `shutdown`. Jolt global registration, world ownership, motion and collision settings, fixed-step defaults and teardown. |
| [Editor camera routing](../../src/editor/editorApp.cpp), [editor camera](../../src/editor/editorCamera.h) | `EditorApp::routeInput`, `updateCamera`, `EditorCamera::setPose`, `screenPointToRay`. Viewport input ownership, headless/replay priority, projection and contact correction. |
| [Terrain contact controller](../../src/editor/terrainContact.cpp), [terrain demand](../../src/physics/terrainDemand.h) | `TerrainContact::update`, `TerrainContact::Runtime::plan`, `covered`, `tick`, `planTerrainDemand`. Scene binding, swept demand, bounded jobs, retained coverage and camera movement. |
| [Collision source](../../src/editor/terrainCollisionSource.cpp), [native emitter](../../src/editor/collisionDx12.cpp), [CUDA emitter](../../src/editor/collisionCuda.cpp) | `collisionRevision`, `collisionSamples`, `makeCollisionEmitter`. Capture density and positive neighbor samples, then emit collision triangles with the selected backend. |
| [Publication tickets](../../src/physics/terrainPublication.h), [Jolt bridge](../../src/physics/voxelCollisionBridge.cpp) | `TerrainPublication`, `VoxelCollisionBridge::cook`, `install`, `moveCapsule`, `releaseChunk`. Stale work rejection, immutable shape cooking, installation, sweeps and removal. |
| [Editor Play physics](../../src/editor/editorPhysics.cpp), [editor frame](../../src/editor/editorApp.cpp) | `EditorPhysics::describeBody`, `beginPlay`, `step`, `endPlay`; `EditorApp::enterPlayMode`, `leavePlayMode`. Authored collider conversion, fixed steps, runtime pose writes and snapshot restore. The editor Play call path is in the CUDA build. |
| [Legacy engine](../../src/core/engine.cpp), [character controller](../../src/physics/characterController.cpp) | `Engine::initializePhysics`, `stepPhysics`, `CharacterController::update`. The legacy runtime wires the Jolt character controller here. Editor camera contact uses the terrain bridge sweep above. |

## Terrain collision data flow

```mermaid
flowchart LR
    P[Camera and eligible body demand] --> D[Bounded terrain page plan]
    A[Scene density and revision] --> S[Capture page and positive halo]
    D --> S
    S --> M[Backend triangle emission]
    M --> C[Worker cooks immutable shape]
    C --> T[Step owner checks ticket and installs]
    T --> Q[Coverage guard and Jolt capsule sweep]
    Q --> E[Editor camera pose]
```

- **Observed.** `TerrainContact::update` runs from the editor camera update when enabled. It requires a bound terrain journal, valid pitch and supported voxel sources. Native DX12 checks that density can describe all voxel layers. CUDA rejects scenes with voxel layers on this path. An explicit legacy heightmap URI is also rejected by this entry point.
- **Observed.** Demand ranks pages from swept world AABBs and measured ready latency. The camera, optional diagnostic sphere and eligible Play body demands contribute to the plan. Native develop supplies the camera and optional sphere. CUDA Play body information augments planning for the separate contact world. The contact bridge installs shapes into that contact world.
- **Enforced.** `collisionSamples` checks the expected footprint revision before and after composing the `33³` lattice, including the three positive faces and their edges/corner. `TerrainPublication` rechecks ticket identity and revision at publication. GPU emission and Jolt cooking occur off the step owner. The step owner installs and queries. Drain worker results and release cooked shapes before tearing down the Jolt runtime.
- **Enforced.** `Runtime::covered` uses installed coverage and revision state before moving. Pending or unavailable coverage clamps travel, and the bridge sweep can independently block it on a triangle. A retained shape can cover a movement disjoint from pending edits. A published empty page can prove empty space; an unready page cannot.
- **Observed.** CUDA Play `EditorPhysics::step` updates transforms at bounded fixed steps. The collider uses a rotated local center offset when mapping Jolt pose back to entity origin. Exiting Editor Play restores the scene snapshot. TerrainContact owns its own bridge and physics world, so collision against that streamed surface does not follow from a CUDA Play body's presence.

## Follow a symptom

| Symptom | Next inspection and validation |
| --- | --- |
| Camera will not cross terrain | Check whether input owns the viewport, then distinguish unsupported source, missing coverage and triangle contact in `TerrainContact::description`, `Runtime::covered` and `moveCapsule`. Inspect the `[Contact]`/optional `[ContactTiming]` logs in a matched scene. |
| Camera crosses a seam or old collider remains | Check `collisionSamples` positive halo, the current publication ticket and any retained shape. Render LOD and collision residency are independent; correlate world coordinates and revisions. See [spatial identity](../contracts/spatial-pages.md) and [edit publication](../contracts/edits-persistence.md). |
| CUDA Play body drifts or editor pose is changed after exit | Check `describeBody`'s local center, `step`'s inverse offset and `EditorApp::leavePlayMode`. Use a scaled off-center mesh, both dynamic and static bodies, and verify Play/exit restoration. |
| Character movement needs a controller change | Use `CharacterController::update` for the legacy engine path. Use the viewport routing and contact sweep for editor camera movement. |

## Validation routes

- Build `TerrainPhysicsTests`, then use `ctest --test-dir <build> -R '^TerrainPhysics$' --output-on-failure`. See [terrain demand](../../tests/suites/test_terrain_demand.cpp), [publication](../../tests/suites/test_terrain_publication.cpp), [topology](../../tests/suites/test_collision_topology.cpp) and [Jolt world tests](../../tests/suites/test_terrain_physics_world.cpp) for the independently exercised boundaries.
- For native end-to-end testing inspect [the terrain physics runner](../../tools/w13_physics.py) and run `python -B tools/w13_physics.py --runtime <mapped-runtime> --scene <case>` through the managed benchmark runner when the scene inputs are available. Confirm that coverage, real Jolt contact and guard behavior all appear in the logs. [Validation and release](../workflows/validation-release.md).
- For editor input use `EditorShortcuts` and manual focus/look/pan cases. Use the CUDA editor for the Play snapshot check.

## Unmerged vehicle runtime

At `feature/wave19-vehicle-runtime` tip `f7817406a933ed979e13ff0dd4fdf76e8bc86b31`, inspect `git show feature/wave19-vehicle-runtime:src/physics/buggy.cpp` for `physics::Buggy::create`, `drive`, `sample` and the local `configure` function. `BuggyConfig` provides spring frequency, damping, travel, anti-roll and wheel tester settings. `configure` converts sprung mass and spring frequency to Jolt spring stiffness and damping. Driver lifecycle and camera routing are in that revision's drive runtime; wheel visuals and procedural/glTF pivots have a separate binding. Read the branch's runtime guide with `git show feature/wave19-vehicle-runtime:docs/w19-runtime.md` before using its build or qualification commands. The `develop` TerrainPhysics suite does not establish vehicle behavior. [Unmerged branch inventory](../decisions/baseline.md#unmerged-branches).
