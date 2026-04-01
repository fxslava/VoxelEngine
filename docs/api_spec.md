# DX12 Engine API Specification

**Current Version:** `v0.10.0`
**Date:** April 2026

## Revision History (Changelog)

* **`v0.10.0`** - *Asynchronous Asset Pipeline & ECS Architecture*
    * **[NEW] Multi-threaded `AssetManager`:** Implemented a non-blocking asset pipeline. Uses worker threads to parse `glTF` and `PNG` files. Employs a thread-safe `GPUUploadTask` queue to feed VRAM in the main thread.
    * **[NEW] Unified Asset Registry:** Assets are tracked via URI StringIDs (e.g., `sys://`, `file://`). Implemented Garbage Collection using `std::shared_ptr` reference counting (`use_count() == 1`).
    * **[NEW] `SystemAssetFactory`:** Abstracted procedural resource generation (checkerboard fallbacks, system cubes). Injects raw byte buffers directly into the `AssetManager`.
    * **[NEW] `cgltf` Integration:** Added robust glTF 2.0 parsing for complex 3D models, automatically extracting Positions, UVs, and Normals into Fat Vertices.
    * **[UPDATED] Pure ECS Data-Oriented Design:** Completely obliterated monolithic OOP classes (`staticMesh`, `ResourceManager`). Replaced with lightweight, branch-free components (`MeshComponent`, `MaterialComponent`, `transform`).
    * **[UPDATED] Strict DirectXMath Layouts:** Refactored `renderer::vertex` to use `<DirectXMath.h>` (`XMFLOAT3`, `XMFLOAT4`) guaranteeing a strict 48-byte memory layout for GPU data contracts.
    * **[FIXED] Compute Buffer Overflows:** Added strict ECS component filtering to `ComputeTessellationPass` to prevent arbitrary mesh data (e.g., 15k-poly helmets) from overflowing the 144-vertex UAV transient buffer.

* **`v0.9.0`** - *Compute-Driven Geometry & Bindless Spaces*
* **`v0.7.0`** - *Frame Graph, Transient Resources & Global Bindless*
* **`v0.6.0`** - *Deferred Rendering, ImGui & Debug Infrastructure*

---

## 1. Core Module
*(Handles OS interactions, high-level math, ECS logic, and Asset loading)*

* **`core::AssetManager`**
    * `loadMeshAsync(uri)` / `loadTextureAsync(uri)`: Dispatches background workers. Returns a `shared_ptr<AssetHandle>` instantly with fallback indices.
    * `update()`: Flushes the `GPUUploadTask` queue, transfers data to VRAM, and atomically updates `AssetHandle` Bindless indices (Pop-in effect).
    * `garbageCollect()`: Reclaims VRAM for handles no longer referenced by the ECS registry.
* **`core::SystemAssetFactory`**
    * `buildFallbacks(...)`: Bootstraps the engine by procedurally generating and registering `sys://textures/fallback` and `sys://meshes/cube`.
* **`core::components`**
    * `MeshComponent`: A pure data struct holding physical `D3D12_VERTEX_BUFFER_VIEW`s for Classic IA and 32-bit indices for Bindless Pulling.
    * `MaterialComponent`: Holds the Bindless SRV index for the Albedo texture.

## 2. Device Module
*(Encapsulates hardware initialization, swapchain, and core rendering surfaces)*
* **`graphics::graphicsDevice`**
* **`graphics::bindlessRegistry`**

## 3. Command & Pipeline Module
*(Abstracts GPU queues, command lists, and render graphs)*
* **`graphics::renderGraph` & `graphics::rgBuilder`**
* **Global Root Signature (Register Spaces)**
    * Unified `ID3D12RootSignature` utilizing logical hardware spaces (`space0`, `space1`, `space2`) to prevent unbounded table overlapping.

## 4. Resource & Memory Module
*(Manages GPU memory, states, and transient pools)*
* **`graphics::gpuTexture` / `graphics::gpuBuffer`**
    * Now strictly owned by the `AssetManager` (as `std::unique_ptr`). ECS components hold no physical pointers.
* **`graphics::renderTargetManager`** (Level 1 Aliasing)
* **`graphics::stagingManager`**

## 5. High-Level Rendering (Implementation)
*(The concrete pipeline assembling the frame)*

* **`renderer::vertex`**
    * Standardized 48-byte Data Contract using `DirectXMath` (`XMFLOAT3 position`, `XMFLOAT4 color`, `XMFLOAT2 uv`, `XMFLOAT3 normal`).
* **`graphics::dx12Renderer`**
    * Implements a **Hybrid Pipeline** allowing runtime toggling between Classic IA rendering and Bindless Vertex Pulling.
* **`renderer::ComputeTessellationPass`**
    * Employs strictly filtered `registry.view` queries to process only geometry explicitly flagged for tessellation, protecting transient UAV buffers from arbitrary scene data.