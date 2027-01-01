# Application entry points and lifetime

Start here for process launch, startup, settings, shutdown or build-target selection. The two editor backends share the Win32/ImGui editor shell, scene APIs and D3D12 graphics. They instantiate different voxel-world implementations. The standalone sample application has its own lifecycle.

## Source map

| Path | Symbols and when to read |
| --- | --- |
| [src/editor/backendLauncher.cpp](../../src/editor/backendLauncher.cpp) and [src/editor/backendSelection.h](../../src/editor/backendSelection.h) | `wmain`, `cudaAvailable`, `selectBackend` and `retryNative` own child process selection, argument forwarding, CUDA readiness and fallback. |
| [src/dxcompute/main.cpp](../../src/dxcompute/main.cpp) | `wmain`, `runSession` and `enableDiagnostics` own native entry, error dialogs, DRED/debug setup and the explicit import-only path. |
| [src/editor/main.cpp](../../src/editor/main.cpp) and [src/editor/editorApp.h](../../src/editor/editorApp.h) | `parseCommandLine`, `runNativeEditor`, CUDA `WinMain` and `EditorRunOptions` connect flags to editor execution. |
| [src/editor/editorApp.cpp](../../src/editor/editorApp.cpp) and [src/editor/bootTask.cpp](../../src/editor/bootTask.cpp) | `initializeCritical`, `queueBootSteps`, `tickBoot`, `finalizeBoot`, `run` and `~EditorApp` define lifetime. Read `BootTask::run` and `BootTask::poll` for the worker handoff. |
| [src/core/window.cpp](../../src/core/window.cpp), [src/input/inputManager.h](../../src/input/inputManager.h) and [src/core/engineContext.h](../../src/core/engineContext.h) | `window`, `InputManager` and `EngineContext::enqueueCommand` / `executeCommands` cover Win32 input and posted work drained by the main loop. |
| [src/editor/dx12EditorWorld.h](../../src/editor/dx12EditorWorld.h) and [src/editor/editorVoxelWorld.h](../../src/editor/editorVoxelWorld.h) | `Dx12EditorWorld` and `EditorVoxelWorld` bridge the editor to native and CUDA compute, respectively. |
| [src/main.cpp](../../src/main.cpp) and [src/core/engine.cpp](../../src/core/engine.cpp) | `WinMain` and `Engine::initialize` / `run` are the separate CUDA-enabled `DX12App` sample. |
| [src/editor/contentDirectory.h](../../src/editor/contentDirectory.h), [src/core/assetInput.h](../../src/core/assetInput.h), [tools/isolith_dev.py](../../tools/isolith_dev.py) | `selectContentDirectory`, `assetInput` and `prepare` connect runtime location, local edits and resolved read-only inputs. |

## Entry points and boot

```mermaid
flowchart TD
    Launcher["EditorApp.exe"] --> DX["EditorDx12.exe"]
    Launcher -->|CUDA selected| CU["EditorCuda.exe"]
    DX --> Shell["EditorApp initializeCritical"]
    CU --> Shell
    Shell --> Worker["BootTask loads scene and prepares backend"]
    Worker --> Ready["Main thread finalizes boot and runs frames"]
    Ready --> Stop["Join workers, flush graphics, destroy backend and renderer"]
```

- `EditorApp.exe` defaults to DX12. Explicit `--backend auto` tries CUDA if the CUDA launcher was compiled in, the sibling executable and required PTX files are present, CUDA initializes, and CUDA device 0 matches DXGI adapter 0 by LUID. Explicit unavailable CUDA exits with status 3. Only Auto retries DX12 after the defined CUDA boot or loader failures.
- `EditorDx12.exe` selects content before init and uses the full editor for ordinary scene arguments. In its `runSession`, `--import-mountain` explicitly selects the legacy importer/viewer. `EditorCuda.exe` starts the shared shell from CUDA `WinMain`.
- Startup creates the window, renderer and editor UI on the main thread. The worker runs scene load and backend preparation in ordered steps. The CUDA worker initializes the compute world and attempts physics startup before scene load. The native worker initializes `Dx12EditorWorld` after load. The main thread presents a loading UI and polls completion. `BootTask::poll` acquires completion and joins before `finalizeBoot` consumes the result. CUDA finalization binds the CUDA context to the main thread for renderer integration.
- The active loop drains `EngineContext` commands, updates assets, resolves scene changes and proceeds through input, world and rendering work. Native MCP transport starts only when `ISOLITH_MCP_INSTANCE` is set and requests are dispatched in this loop. Named-pipe transport details belong to [the existing MCP documentation](../../tools/isolith_mcp/README.md).
- Teardown joins boot, shuts down authoring workers and finishes outstanding scene file work. It flushes and retires the live renderer pipeline before destroying the voxel world, then destroys the renderer. The CUDA material decoder is called out in code as a pipeline resource living in the voxel CUDA context. Preserve this dependency when changing shutdown.

## Configuration and build ownership

- [src/core/engineConfig.h](../../src/core/engineConfig.h) and [src/core/engineConfig.cpp](../../src/core/engineConfig.cpp) define `EngineConfig`, `load` / `save` and `clamp` for `engineConfig.json`. [src/editor/editorVoxelWorld.cpp](../../src/editor/editorVoxelWorld.cpp) loads it in `EditorVoxelWorld::initializeCompute`. For native environment options start with [src/core/graphicsOptions.h](../../src/core/graphicsOptions.h) and the option's call site. For persisted VSync, motion and lighting preferences read [src/editor/input/graphicsPreference.h](../../src/editor/input/graphicsPreference.h), including `graphicsProfile` and `LightingPreference`. Scene settings are serialized separately. Check each option's precedence in its backend and keep session overrides distinct from explicit preference writes.
- Native executable-side `config/isolith.version` selects versioned seed content copied to the per-user editor directory with `skip_existing`. Portable content can live beside the binary. In a development runtime, `assetInput` uses `ISOLITH_ASSET_MAP` only when the requested path is missing locally. The map is loaded once per process. Keep writable outputs, settings and scene sidecars private. A missing map or stale input can fail at content load even if the build succeeded.
- [CMakeLists.txt](../../CMakeLists.txt) and [cmake/NativeDX12.cmake](../../cmake/NativeDX12.cmake) define C++17, `VOXEL_ENABLE_CUDA=AUTO|ON|OFF`, `engine_core`, `engine_rhi`, `engine_physics`, native libraries and both editor targets' shared runtime location. `EditorApp` builds and deploys native `EditorDx12`; CUDA-enabled builds also add `EditorCuda` and PTX. CUDA enables `engine_compute`, `engine_renderer` and the separate sample. [src/editor/editorSources.cmake](../../src/editor/editorSources.cmake) lists shared editor sources, [src/editor/CMakeLists.txt](../../src/editor/CMakeLists.txt) defines the CUDA target, and [cmake/PostBuild.cmake](../../cmake/PostBuild.cmake) defines `setup_runtime_environment` for runtime dependencies. [cmake/Dependencies.cmake](../../cmake/Dependencies.cmake) pins vendor inputs. Use the managed workspace build for private output and resolved inputs.

## Changes and checks

| Task | Minimum check |
| --- | --- |
| Add a command-line option | Trace `wmain` forwarding and `parseCommandLine`, then smoke the intended backend and mode. Test the other build only if the flag shares the editor shell. |
| Diagnose startup failure or wrong backend | Confirm child selection and deployed DLLs/PTX, then inspect the selected runtime's engine log. Check [backend selection tests](../../tests/suites/test_backend_selection.cpp) via `NativeVoxelContracts`; use both launcher modes on a compatible machine for actual fallback or parity. |
| Change config defaults | Inspect who reads them and when. Run the [EngineConfig suite](../../tests/suites/test_engine_config.cpp) via `NativeVoxelContracts` or CUDA `EngineConfig`. Check with a fresh profile and an existing profile. |
| Rearrange startup/shutdown or add worker work | Preserve the worker publication and join boundary. Run the [progress suite](../../tests/suites/test_async_progress.cpp) via CUDA `AsyncProgress` and a bounded editor boot and quit with actual assets. A worker failure or loading wait can occur before any scene frame is counted. |

See [validation and release](../workflows/validation-release.md) for executable targets, diagnostics and smoke tests.
