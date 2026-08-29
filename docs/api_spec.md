# DX12 Engine API Specification

> ## ⚠️ FROZEN at v0.10.0 (April 2026). Do not read §1–§11 as current.
>
> The changelog below is a genuine historical record and is kept for that. **The API reference
> sections after it are not maintained** and describe an engine roughly a third of the size of
> the present one — the whole of `src/compute/svo/` (CSG, paging, the codec, virtual geometry,
> the vista) and the whole of `src/editor/` post-date it and appear nowhere here.
>
> **Read [`docs/architecture/`](architecture/README.md) instead.** In particular
> [`07-module-map.md`](architecture/07-module-map.md) is the "where do I look for what" table
> this document used to be.
>
> **Known-wrong specifics, verified at `d04448a`** — these are the ones most likely to be acted on:
>
> | §10 / §11 says | the code |
> |---|---|
> | the `HybridPipeline` runs **6 passes** | it runs **12**. Missing here: `IndirectVoxelPass`, `PageIdFeedbackPass`, `WorldPosProbePass`, `DebugViewPass`, `GridPass`, `CursorBoxPass` |
> | `renderer::vertex` is a **48-byte** contract of four fields | it has **five** — `tangent` was added — so it is **60 bytes**. That number is also `PingPongMeshCache::kVertexStride` and the stride the shell shader's input layout declares, and getting it wrong misreads every mesh buffer in the engine |
> | `SimulationEngine::update(entt::registry&, float dt)`, with *"DX12 fence sync and ECS iteration currently stubbed"* | `update(registry, dt, waitValue, signalValue)`. Neither is stubbed: the fence handshake is the frame's ordering primitive (see [`05-execution-and-sync.md`](architecture/05-execution-and-sync.md)) |
> | `ParticleSoA` | `ParticleSlice` |
> | `CollisionNode` — *Planned* | implemented (`src/kernels/collision.cu`) |
> | `ForcesNode` — *Planned* | does not exist; `KinematicsNode` took that role |
> | `dx12Renderer` is the application renderer | it still exists, but the editor runs `editor::EditorRenderer` — offscreen scene target plus an ImGui-only swap chain — and **`EditorApp` is the real composition root** |

**Current Version:** `v0.10.0`
**Date:** April 2026

---

## Revision History (Changelog)

* **`v0.10.0`** — *Asynchronous Asset Pipeline & ECS Architecture*
    * **[NEW] Multi-threaded `AssetManager`:** Non-blocking asset pipeline using background `std::thread` workers for glTF and PNG parsing. A thread-safe `GPUUploadTask` queue feeds VRAM uploads exclusively on the main thread.
    * **[NEW] Heightmap & Grid Loading:** `loadHeightmapAsync` (`.r32` raw float format) and `loadGridAsync` (procedural `N×M` displacement grid) added to `AssetManager`. Mountain terrain (2000×2000 units, 1024×1024 grid) with height-driven displacement shader.
    * **[NEW] Unified Asset Registry:** Resources tracked via URI StringIDs (`sys://`, `file://`, `proc://`). Garbage collection via `std::shared_ptr` reference counting (`use_count() == 1`).
    * **[NEW] `SystemAssetFactory`:** Procedural generation of fallback checkerboard textures (`sys://textures/fallback`) and system cube mesh (`sys://meshes/cube`) injected directly into `AssetManager`.
    * **[NEW] `cgltf` Integration:** Robust glTF 2.0 parsing extracting Positions, Normals, UVs, and Tangents into a strict 48-byte `renderer::vertex` layout.
    * **[NEW] `core::MaterialManager`:** Template-driven material system. `registerTemplate` builds a property layout from shader reflection data. `createMaterial` produces a `MaterialComponent` with a typed CPU-side constant buffer (`setFloat`, `setFloat3`, `setFloat4`, `setTexture`).
    * **[NEW] `input::InputManager` & `core::FreeFlyCameraController`:** Win32 keyboard/mouse input captured via `processMessage`. `FreeFlyCameraController` implements `iCameraController` with WASD + right-mouse-drag 6DOF navigation and Shift-sprint.
    * **[UPDATED] Pure ECS Data-Oriented Design:** Removed monolithic OOP classes. Scene entities hold pure component structs (`MeshComponent`, `MaterialComponent`, `transform`, `CameraComponent`, `PointLightComponent`).
    * **[UPDATED] Strict DirectXMath Layouts:** `renderer::vertex` uses `XMFLOAT3/XMFLOAT4` guaranteeing a strict 48-byte GPU data contract (Position, Color, UV, Normal, Tangent).
    * **[FIXED] Compute Buffer Overflows:** Strict ECS `RenderPipeline` enum filtering in `ComputeTessellationPass` prevents arbitrary mesh data (e.g., 15k-poly helmets) from overflowing the 144-vertex UAV transient buffer.

* **`v0.9.0`** — *Compute-Driven Geometry & Bindless Spaces*
    * **[NEW] GPU-Driven Pipeline:** Compute Shader (`compute_tess.hlsl`) for on-the-fly geometry generation (tessellation + spherization) into UAVs.
    * **[NEW] Bindless Vertex Pulling:** Hybrid Pipeline bypassing the Input Assembler. Vertex Shader fetches vertex data from a global `StructuredBuffer` heap using `SV_VertexID`.
    * **[UPDATED] Bindless Register Spaces:** Root Signature divided into logical hardware spaces to prevent unbounded table overlapping (`space0` Textures/UAVs, `space1` Vertex Buffers, `space2` Index Buffers).
    * **[UPDATED] Render Graph Compute Support:** `writeCompute`/`readCompute` intents added to `rgBuilder`. Graph now automatically inserts `UAV` barriers and `NON_PIXEL_SHADER_RESOURCE` transitions between Compute and Graphics passes.
    * **[UPDATED] Vertex Structure:** `renderer::vertex` standardized to 48 bytes (Position, Color, UV, Normal) preventing memory overlap during Compute thread dispatches.

* **`v0.8.0`** — *PBR Pipeline, TAA, Postprocessing & Terrain*
    * **[NEW] PBR Lighting Model:** Full Physically Based Rendering pipeline (`pbr.hlsl`, `lighting.hlsl`). Cook-Torrance BRDF with GGX distribution. Albedo, Normal, MetalRoughness, AO, Emissive texture maps resolved via Bindless indices from `MaterialComponent`.
    * **[NEW] Per-Channel Scalar Routing:** Roughness and metallic each name which channel of the packed MetalRoughness map they sample (`roughnessChannel`, `metallicChannel`; 0=R, 1=G, 2=B, 3=A), so glTF's G/B packing, an ORM pack, or a single shared greyscale mask are all describable without a shader change. Resolved by `SelectChannel()` in `common.hlsli` and set from the document by `core::importGltfMaterial`.
    * **[NEW] Point Light System:** `PointLightComponent` (`color`, `intensity`, `radius`) stored on scene entities. `PointLightGPU` (aligned 32-byte struct) packed into a structured buffer uploaded each frame via `dynamicBufferManager`.
    * **[NEW] Temporal Anti-Aliasing (TAA):** History buffer accumulation pass (`taa.hlsl`) in HDR space with jittered projection matrix. Debug toggle via `DebugVariable`.
    * **[NEW] Postprocessing Pass:** HDR-to-LDR tonemapping and gamma correction (`postprocess.hlsl`). Operates as a Compute pass reading from the HDR render target.
    * **[NEW] Heightmap Terrain Support:** `loadHeightmapAsync` for `.r32` raw float maps. Vertex shader displacement via `heightTexIdx` and `heightScale` material properties.
    * **[NEW] `input::InputManager`:** Win32 message-driven keyboard/mouse state manager. `isKeyDown`, `isKeyPressed`, `getMouseDelta`.
    * **[NEW] `core::FreeFlyCameraController`:** Spectator camera with pitch/yaw from mouse delta and WASD+QE movement. Implements `iCameraController` interface.
    * **[UPDATED] Tangent Support:** `renderer::vertex` extended with tangent vector for correct normal map TBN matrix construction.
    * **[UPDATED] RenderGraph Output Pass:** Final `OutputPass` composites postprocessed frame to the SwapChain BackBuffer.

* **`v0.7.0`** — *Frame Graph, Transient Resources & Global Bindless*
    * **[NEW] Render Graph Architecture:** Lambda-based `renderGraph` and `rgBuilder` for declarative pass submission. Automates `D3D12_RESOURCE_BARRIER` generation and resource state tracking.
    * **[NEW] Render Target Manager:** Transient resource pool (Level 1 Aliasing) for `gpuTexture` reuse by `textureDesc`.
    * **[NEW] Global Root Signature:** Single unified `ID3D12RootSignature` across all PSOs. Slot 0: Root Constants (`b0, space0`). Slot 1: SceneData CBV (`b1, space0`). Slot 2: Textures SRV (`t0, space0`). Slot 3: Vertex Buffers SRV (`t0, space1`). Slot 4: Index Buffers SRV (`t0, space2`). Slot 5: Compute UAV (`u0, space0`).
    * **[NEW] High-Level Abstractions:** `core::camera`, `core::transform`, `graphics::staticMesh` (later replaced by ECS components).
    * **[NEW] UTF-8 Everywhere:** `core::stringToWstring` Win32 converter bridging `std::string` resource names to DX12 debug APIs.

* **`v0.6.0`** — *Deferred Rendering, ImGui & Debug Infrastructure*
    * **[NEW] Deferred Rendering:** G-Buffer generation pass with MRT for Albedo and Normal data.
    * **[NEW] Dear ImGui:** Docking branch integrated, bound to the DX12 Bindless SRV heap and Win32 message pump.
    * **[NEW] Debug System:** `core::DebugRegistry` & `core::DebugVariable` (Self-Registering Objects pattern). Supports `bool`, `int`, `float`, `std::string`, `EnumData`. `renderImGui()` auto-generates functional widgets.
    * **[NEW] `DX_CHECK` macro:** HRESULT validation with `ID3D12InfoQueue` debugger break on `ERROR`/`CORRUPTION`.

* **`v0.5.0`** — *Bindless Rendering, Texturing & Agility SDK*
    * **[NEW] Bindless Architecture (SM 5.1):** Global shader-visible SRV heap with integer index binding via Root Constants.
    * **[NEW] DirectX 12 Agility SDK** (v1.614.0) via CMake/NuGet.
    * **[NEW] `gpuTexture`:** Encapsulates `D3D12MA::Allocation` for Depth-Stencil and 2D textures.
    * **[UPDATED] `stagingManager`:** `uploadTexture` via `UpdateSubresources` for correct swizzled VRAM alignment.

* **`v0.4.0`** — *Memory Management & Profiling*
    * **[NEW]** `D3D12MemoryAllocator` (D3D12MA) replacing manual `CreateCommittedResource`.
    * **[NEW]** GPU event markers (`WinPixEventRuntime`): `beginEvent`, `endEvent`, `setMarker`.
    * **[NEW]** RenderDoc In-App API: `startCapture()` / `endCapture()`.
    * **[NEW]** `setName()` debug naming for GPU allocations.

* **`v0.3.0`** — *3D Geometry, Resize & Stability*
    * SwapChain resizing, Device Lost (TDR) recovery protocol, Index Buffer support, 3D MVP matrix streaming.

* **`v0.2.0`** — *Hardware Abstraction & Depth Buffer*
    * Extracted `graphicsDevice` and `graphicsSettings`. Added Depth-Stencil Buffer (DSV).

* **`v0.1.0`** — *Initial Architecture Baseline*
    * Core, Command, Resource, and Pipeline modules defined. `d3d12CommandQueue`, `d3d12CommandList` with smart barriers. Descriptor allocators, `shaderReflector`, `rootSignatureBuilder`, `graphicsPsoBuilder`.

---

## 1. Core Module
*(OS window, engine loop, debug tooling, hashing)*

* **`core::Engine`**
    * Owns all subsystems. Wires up `EngineContext` and hands it to the active `iScene`.
    * `initialize()`: Bootstraps window, device, pipeline, assets, CUDA, input, and scene.
    * `run()`: Main loop — `inputManager.update()` → `scene.update(dt)` → `assetManager.update()` → `renderer.render(registry)`.
* **`core::EngineContext`**
    * Shared POD passed to scenes and systems. Fields: `device`, `pipeline`, `assets`, `materials`, `input`, `cuda`.
    * `enqueueCommand(fn)` / `executeCommands()`: Thread-safe deferred command queue for cross-thread engine mutations.
    * `cmdApplyGraphics`: Callback to request `graphicsSettings` changes from scene code.
* **`core::window`**
    * `initialize(title, width, height, iRenderer*)`: Creates Win32 window.
    * `run()`: Win32 message pump forwarding `WM_*` to `InputManager` and resize events to the renderer.
* **`core::iRenderer`** — Abstract interface: `initialize`, `destroy`, `render(registry)`, `resize`.
* **`core::dxHelper`** — `DX_CHECK(hr)` macro with file/line debug break on failure. `stringToWstring` UTF-8 converter.
* **`core::DebugRegistry` / `core::DebugVariable`** — Self-registering developer variables. Types: `bool`, `int`, `float`, `std::string`, `EnumData`. `renderImGui()` auto-generates the debug panel.
* **`core::DebugUI`** — Owns ImGui frame lifecycle (`newFrame`, `render`) and binds it to the DX12 descriptor heap.
* **`core::hash_combine<T>(seed, v)`** — FNV-1a inspired hash mixer. `hash_memory(seed, ptr, size)` for arbitrary byte ranges.
* **`core::hashString(str)`** — Compile-time `constexpr` FNV-1a hash for shader property name constants.

---

## 2. Scene Module
*(ECS registry, components, camera, controllers)*

* **`core::iScene`** — Abstract: `init(EngineContext*)`, `update(float dt)`. Owns `entt::registry`.
* **`core::TestScene`** — Reference implementation: cube (Classic IA), DamagedHelmet (glTF PBR), Mountain terrain (heightmap displacement), 4 point lights. Demonstrates async pop-in pattern.
* **`core::camera`**
    * `setPosition(x,y,z)`, `lookAt(x,y,z)`, `setPerspective(fov, aspect, near, far)`.
    * `getViewMatrix()` → `XMMATRIX`, `getProjectionMatrix()` → `XMMATRIX`.
    * `getPosition()` → `XMFLOAT3`, `getForward()` → normalized `XMFLOAT3`.
* **`core::iCameraController`** — Interface: `possess(camera&)`, `update(float dt, camera&)`.
* **`core::FreeFlyCameraController`**
    * Spectator 6DOF controller. Right-mouse-drag to rotate (yaw/pitch). WASD+QE to translate. Shift for 3× speed.
    * `setSpeed(float)`, `setPosition(XMFLOAT3)`.
* **ECS Components** (pure POD structs, `scene::` or `core::` namespace):
    * `MeshComponent`: `vbSrvIndex`, `ibSrvIndex`, `vbView`, `ibView`, `indexCount`, `pipeline (RenderPipeline enum)`.
    * `MaterialComponent`: CPU constant buffer blob. `setFloat/Float3/Float4/Uint/Texture(propertyHash, value)`. `getData()`, `getSize()`.
    * `transform`: `position (XMFLOAT3)`, `rotation (XMFLOAT3)`, `scale (XMFLOAT3)`. `updateHistory()` for TAA motion vectors.
    * `CameraComponent`: wraps `camera`, `isMain`, `isActive`.
    * `PointLightComponent`: `color (XMFLOAT3)`, `intensity (float)`, `radius (float)`.
    * `PointLightGPU`: 32-byte `alignas(16)` GPU layout for structured buffer upload.
    * `scene::LagrangianSimulationComponent`: Owns `compute::SimGraph`, shared `rhi::gpuBuffer` (positions, velocities), `CUexternalMemory` handles, `maxParticles`, `isGraphBaked`.

---

## 3. Input Module

* **`input::InputManager`**
    * `initialize()`, `update()` (call at frame start to snapshot previous key states).
    * `processMessage(UINT msg, WPARAM, LPARAM)`: Handles `WM_KEYDOWN/UP`, `WM_RBUTTONDOWN/UP`, `WM_MOUSEMOVE`.
    * `isKeyDown(vkCode)`: True while held. `isKeyPressed(vkCode)`: True only on the frame of first press.
    * `isRightMouseDown()`, `getMouseDeltaX()`, `getMouseDeltaY()`.

---

## 4. RHI Module — Device
*(Hardware init, swapchain, display, descriptor heaps)*

* **`rhi::graphicsSettings`** — Config struct: `renderWidth`, `renderHeight`, `vsync`, `fullscreen`, `frameCount`.
* **`rhi::graphicsDevice`**
    * `initialize(HWND, graphicsSettings)`: Bootstraps D3D12 device, DXGI factory, swapchain, D3D12MA allocator, global `bindlessRegistry`, DSV heap, depth buffer. Hooks RenderDoc API if `USE_PROFILING` defined.
    * `present()`, `flush()`, `resize(w,h)`, `setRenderResolution(rw, rh)`, `setVsync(bool)`.
    * `getNativeDevice()`, `getMainQueue()`, `getFrameIndex()`, `getSettings()`.
    * `getDepthTexture()`, `getDepthFormat()`, `getAllocator()`, `getRegistry()`, `getDisplayManager()`.
    * `startCapture()`, `endCapture()` — RenderDoc programmatic frame capture.
* **`rhi::DisplayManager`** — Manages per-frame BackBuffer `gpuTexture` wrappers and swapchain descriptor allocation.
* **`rhi::bindlessRegistry`**
    * Owns the global shader-visible `CBV_SRV_UAV` heap (up to 100,000 entries).
    * `allocate()` → `bindlessIndex`. `free(bindlessIndex)`. Thread-safe via `std::mutex`.
    * `createSrvTexture2D`, `createUavTexture2D`, `createSrvBuffer`, `createUavBuffer`.

---

## 5. RHI Module — Command
*(Queues, command lists, fences)*

* **`rhi::d3d12CommandQueue`** — `initialize`, `executeCommandList`, `flush()` (CPU blocks until GPU done).
* **`rhi::d3d12CommandList`**
    * `reset(frameIndex)`, `close()`.
    * `transitionBarrier(resource, stateBefore, stateAfter)` — Smart state-tracking barrier.
    * `clearRenderTarget(rtv, color)`, `clearDepthStencil(dsv, depth, stencil)`.
    * `setRenderTargets(rtvs, dsv)`, `setViewport`, `setScissor`.
    * `setVertexBuffers`, `setIndexBuffer`, `drawIndexedInstanced`, `drawInstanced`.
    * `dispatch(x, y, z)` — Compute thread group dispatch.
    * `setDescriptorHeaps`, `setGraphicsRoot32BitConstant`, `setGraphicsRootConstantBufferView`, `setGraphicsRootDescriptorTable`.
    * `beginEvent(r,g,b,name)`, `endEvent()`, `setMarker` — PIX/RenderDoc profiling markers.
    * `getGraphicsCommandList()` — Exposes raw `ID3D12GraphicsCommandList*` for Render Graph barrier injection.

---

## 6. RHI Module — Memory
*(Descriptors, staging, dynamic buffers)*

* **`rhi::linearDescriptorAllocator`** — Linear bump allocator for CPU-side non-shader-visible heaps (RTV, DSV).
* **`rhi::poolDescriptorAllocator`** — Pool allocator with free-list for long-lived CPU descriptors.
* **`rhi::stagingManager`** — Upload heap management. `uploadTexture`, `uploadBuffer` via `UpdateSubresources`.
* **`rhi::dynamicBufferManager`** — Per-frame ring buffer for transient CPU-writable data (constant buffers, point light arrays).

---

## 7. RHI Module — Pipeline
*(PSO cache, shaders, root signatures, render states)*

* **`rhi::PipelineManager`**
    * `initialize(device, assetManager)`.
    * `getGlobalRootSignature()` → `ID3D12RootSignature*`.
    * `getGraphicsPSO(name, vsDesc, psDesc, inputLayout, rtvFormats, dsvFormat, renderState)` — Cached PSO lookup/compile.
    * `getComputePSO(name, csDesc)` — Cached compute PSO.
    * `getShaderReflector(desc)` → `const shaderReflector*` — Exposes compiled shader reflection for `MaterialManager` template registration.
* **`rhi::shaderSystem` / `rhi::shaderCache`** — Shader compilation, caching, and hot-reload support.
* **`rhi::shaderReflector`** — Extracts constant buffer variable names, offsets, and sizes from compiled DXIL reflection.
* **`rhi::rootSignatureBuilder`** — Fluent builder for `ID3D12RootSignature` construction.
* **`rhi::RenderStateDesc`** — Descriptor for blend, rasterizer, and depth-stencil state. Factory methods: `Opaque()`, `AlphaBlend()`, `Additive()`.

---

## 8. RHI Module — Resources

* **`rhi::gpuResource`** — Base class: `ID3D12Resource*`, `D3D12MA::Allocation`, `D3D12_RESOURCE_STATES`. `getNative()`, `getState()`, `setState()`, `destroy()`.
* **`rhi::gpuTexture`** *(inherits `gpuResource`)*
    * Creation via `graphicsDevice` helpers.
    * `getRtv()`, `getDsv()`, `getSrv()`, `getUav()` → `bindlessIndex` handles.
* **`rhi::gpuBuffer`** *(inherits `gpuResource`)*
    * Vertex, Index, Structured, UAV buffer storage.
    * `getSrv()`, `getUav()` → `bindlessIndex`.

---

## 9. Asset Module

* **`core::AssetHandle`** — Shared handle tracking `AssetState` (`Unloaded → LoadingCPU → UploadingGPU → Ready / Failed`). Atomic `textureIndex`, `vbIndex`, `ibIndex`. Owns `unique_ptr<gpuTexture>` and `unique_ptr<gpuBuffer>` resources.
* **`core::AssetManager`**
    * `initialize(device, stagingManager, fallbackTexIdx)`.
    * `loadTextureAsync(uri)` → `shared_ptr<AssetHandle>`: PNG via `stb_image` on a background thread.
    * `loadMeshAsync(uri)` → `shared_ptr<AssetHandle>`: glTF 2.0 via `cgltf` on a background thread.
    * `loadHeightmapAsync(uri, width, height)` → `shared_ptr<AssetHandle>`: Raw `.r32` float32 heightmap.
    * `loadGridAsync(uri, sizeX, sizeZ, worldWidth, worldDepth)` → `shared_ptr<AssetHandle>`: Procedural displacement grid mesh.
    * `update()`: Flushes `uploadQueue` on the main thread; atomically swaps Bindless indices (pop-in effect).
    * `garbageCollect()`: Destroys handles with `use_count() == 1`.
    * `registerProceduralAsset(uri, texture, ...)`: Injects externally-created resources into the registry.
    * `getAsset(uri)` → `shared_ptr<AssetHandle>`: Synchronous cache lookup.
* **`core::SystemAssetFactory`**
    * `buildFallbacks(device, registry, assetManager)`: Generates `sys://textures/fallback` (checkerboard 4×4) and `sys://meshes/cube`.

---

## 10. Renderer Module

* **`renderer::dx12Renderer`** *(implements `core::iRenderer`)*
    * Owns `renderGraph`, `renderTargetManager`, `HybridPipeline`.
    * `render(entt::registry&)`: Rebuilds and executes the graph each frame.
* **`renderer::renderGraph` & `renderer::rgBuilder`** — See `docs/renderGraph/spec.md` for full specification.
* **`renderer::renderTargetManager`** — Transient resource pool. `acquire(textureDesc)`, `acquireBuffer(bufferDesc)`, `release`, `releaseBuffer`, `getPersistentTarget`.
* **`core::MaterialManager`**
    * `registerTemplate(name, propertyLayout, bufferSize)`: Registers a shader-reflected material template.
    * `createMaterial(templateName)` → `MaterialComponent`: Allocates a zeroed CPU constant buffer bound to the template layout.
* **`renderer::vertex`** — 48-byte GPU data contract: `XMFLOAT3 position`, `XMFLOAT4 color`, `XMFLOAT2 uv`, `XMFLOAT3 normal`.

### Render Passes (HybridPipeline order)

| Pass | Class | Description |
|---|---|---|
| 1 | `ComputeTessellationPass` | GPU geometry generation into UAV. Filters by `RenderPipeline::BindlessTessellation`. |
| 2 | `GeometryPass` | G-Buffer fill (Albedo MRT). PBR material constant buffer upload via `dynamicBufferManager`. |
| 3 | `LightingPass` | Deferred PBR lighting. Reads G-Buffer SRVs, point light structured buffer. Cook-Torrance BRDF. |
| 4 | `TransparentPass` | Forward alpha-blended geometry over the HDR target. |
| 5 | `TAAPass` | Temporal Anti-Aliasing in HDR space. History buffer accumulation. Disabled if `isEnabled()` returns false. |
| 6 | `OutputPass` | HDR tonemapping + gamma correction to SwapChain BackBuffer. |

---

## 11. Compute Module (CUDA)

* **`CudaManager`**
    * `initialize()`: Sets up CUDA Driver API context and main stream via `cuDeviceGet` / `cuCtxCreate`.
    * `isAvailable()` → `bool`.
    * `loadFatbin(path)` → `CUmodule`, `getKernel(module, name)` → `CUfunction`.
    * `importDx12Buffer(sharedHandle, size, outExtMem)` → `CUdeviceptr`: NT Handle import for Zero-Copy interop.
    * `importDx12Fence(sharedHandle)` → `CUexternalSemaphore`: Cross-API synchronization primitive import.
    * `getContext()`, `getMainStream()`.
* **`compute::SimulationEngine`**
    * `initialize(CudaManager*)`, `destroy()`.
    * `update(entt::registry&, float dt)`: Iterates `LagrangianSimulationComponent` entities, synchronizes with DX12, launches `SimGraph`. *(DX12 fence sync and ECS iteration currently stubbed — see CUDA tech debt.)*
* **`compute::SimGraph`**
    * `initialize(CudaManager*)`, `setParticles(ParticleSoA)`, `setEnvironment(EnvironmentPayload)`.
    * `addNode<T>(args...)` → `T*`: Adds a typed `iSimNode` to the pipeline.
    * `bake()` → `bool`: Compiles all nodes into a single `CUgraphExec`. Uses linear dependency chain (Node1 → Node2 → Node3). Hardcoded `dt = 0.016f` *(known debt)*.
    * `launch(CUstream)`: Submits the compiled graph with a single CPU call.
    * `destroy()`.
* **`compute::iSimNode`** — Interface: `initialize(CudaManager*)`, `buildGraphNode(graph, deps, particles, env, dt)` → `CUgraphNode`.
* **Data Contracts** (`simContracts.h`):
    * `ParticleSoA`: `positions (CUdeviceptr float4)`, `velocities (CUdeviceptr float4)`, `maxParticles`, `activeCount (CUdeviceptr uint32_t)`.
    * `EnvironmentPayload`: `heightmap (CUtexObject)`, `heightmapScaleX/Z`, `heightmapMaxY`.

### Implemented Kernels

| File | Node | Status |
|---|---|---|
| `src/kernels/emitter.cu` | `compute::EmitterNode` | Implemented |
| — | `compute::ForcesNode` | Planned (design.md) |
| — | `compute::CollisionNode` | Planned (design.md) |
