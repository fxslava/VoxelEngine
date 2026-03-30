# DX12 Engine API Specification

**Current Version:** `v0.9.0`
**Date:** March 2026

## Revision History (Changelog)

* **`v0.9.0`** - *Compute-Driven Geometry & Bindless Spaces*
    * **[NEW]** **GPU-Driven Pipeline:** Implemented a Compute Shader (`compute_tess.hlsl`) for on-the-fly geometry generation (tessellation and spherization) directly into Unordered Access Views (UAVs).
    * **[NEW]** **Bindless Vertex Pulling:** Introduced a Hybrid Pipeline. Added a modern PSO that bypasses the Input Assembler (`Input Layout`). The Vertex Shader now fetches vertex data manually from a global `StructuredBuffer` heap using `SV_VertexID`.
    * **[UPDATED]** **Bindless Register Spaces:** Resolved Root Signature descriptor overlapping by dividing unbounded tables into logical hardware spaces (`space0` for Textures/UAVs, `space1` for Vertex Buffers, `space2` for Index Buffers).
    * **[UPDATED]** **Render Graph Compute Support:** Added `writeCompute` and `readCompute` intents to `rgBuilder`. The graph now automatically inserts `UAV Barriers` and L2 cache flush transitions between Compute and Graphics passes.
    * **[UPDATED]** **Vertex Structure:** Standardized the `vertex` memory layout to strictly 48 bytes (Position, Color, UV, Normal) to prevent memory overlap and data duplication during Compute thread dispatches.
* **`v0.7.0`** - *Frame Graph, Transient Resources & Global Bindless*
    * **[NEW]** **Render Graph Architecture:** Implemented a Lambda-based `renderGraph` and `rgBuilder` for declarative pass submission. Completely automates `D3D12_RESOURCE_BARRIER` generation and resource state tracking across frames.
    * **[NEW]** **Render Target Manager:** Created a transient resource pool (Level 1 Aliasing) for `gpuTexture` reuse. Encapsulates memory allocation and RTV/SRV descriptor caching based on lightweight `textureDesc` requests.
    * **[NEW]** **Global Root Signature:** Replaced PSO-specific root signatures with a single global bindless signature.
    * **[NEW]** **High-Level Engine Abstractions:** Decoupled game logic from the renderer. Introduced `core::camera`, `core::transform`, and `graphics::staticMesh`.
    * **[NEW]** **UTF-8 Everywhere:** Standardized all resource naming across the engine to use `std::string`. Introduced Win32-based converter to safely bridge with the DX12 API.
* **`v0.6.0`** - *Deferred Rendering, ImGui & Debug Infrastructure*
    * **[NEW]** Transitioned to **Deferred Rendering** architecture. Implemented G-Buffer generation pass with Multiple Render Targets (MRT) for Albedo and Normal data.
    * **[NEW]** Integrated **Dear ImGui** (Docking branch) for real-time developer UI, fully bound to the DX12 Bindless SRV heap and Win32 message pump.
    * **[NEW]** Created `DebugRegistry` and `DebugVariable` system using the Self-Registering Objects pattern.
    * **[NEW]** Introduced `DX_CHECK` macro (`core::dxHelper`) for robust HRESULT validation.
* **`v0.5.0`** - *Bindless Rendering, Texturing & Agility SDK*
* **`v0.4.0`** - *Memory Management & Profiling*
* **`v0.3.0`** - *3D Geometry, Resize & Stability*
* **`v0.2.0`** - *Hardware Abstraction & Depth Buffer*
* **`v0.1.0`** - *Initial Architecture Baseline*

---

## 1. Core Module
*(Handles OS interactions, high-level math, and global state)*

* **`core::window`**
    * `initialize(...)`: Creates a Win32 window and binds the object instance.
    * `run(iRenderer* renderer)`: Message pump and render loop.
* **`core::iRenderer`**
    * Abstract interface for graphics backends (`initialize`, `destroy`, `render`, `resize`).
* **`core::dxHelper`**
    * `DX_CHECK(hr)`: Macro that intercepts `HRESULT` errors, resolves human-readable system messages.
    * `stringToWstring(str)`: Safe UTF-8 to UTF-16 conversion for DX12 debug names.
* **`core::DebugRegistry` & `core::DebugVariable`**
    * Centralized registry for global developer variables using Self-Registration.
* **`core::camera` & `core::transform`**
    * Encapsulates 3D spatial math, FOV, Aspect Ratio, and generates `View`, `Projection`, and `Model` (`XMMATRIX`) data for the `SceneData` Constant Buffer.

## 2. Device Module
*(Encapsulates hardware initialization, swapchain, and core rendering surfaces)*

* **`graphics::graphicsDevice`**
    * Core hardware wrapper. Owns DXGI Factory, ID3D12Device, SwapChain, Main Queue, and Global Descriptor Heaps.
* **[NEW] `graphics::bindlessRegistry`**
    * Manages the global `D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV`. Allocates unique integer indices for textures, buffers, and UAVs.

## 3. Command & Pipeline Module
*(Abstracts GPU queues, command lists, and render graphs)*

* **`graphics::d3d12CommandList`**
    * `transitionBarrier(...)`: Smart barrier that tracks resource states automatically.
    * **[NEW]** `dispatch(...)`: Submits compute thread groups for execution.
* **`graphics::renderGraph` & `graphics::rgBuilder`**
    * Lambda-based execution graph. Separates `Setup` (virtual resource declaration) from `Execute` (command recording).
    * Dynamically calculates `TRANSITION` and `UAV` barriers based on physical resource states tracking.
* **[UPDATED] Global Root Signature (Register Spaces)**
    * Unified `ID3D12RootSignature` used across all PSOs, utilizing Register Spaces to prevent unbounded table overlaps:
        * **Slot 0**: Root Constants (`b0`, `space0`)
        * **Slot 1**: SceneData CBV (`b1`, `space0`)
        * **Slot 2**: Unbounded Textures SRV (`t0`, `space0`)
        * **Slot 3**: Bindless Vertices SRV (`t0`, `space1`)
        * **Slot 4**: Bindless Indices SRV (`t0`, `space2`)
        * **Slot 5**: Compute Output UAV (`u0`, `space0`)

## 4. Resource & Memory Module
*(Manages GPU memory, states, and transient pools)*

* **`graphics::gpuTexture` / `graphics::gpuBuffer`**
    * Encapsulates resource creation, strictly binding `D3D12MA::Allocation`.
* **`graphics::renderTargetManager`**
    * Level 1 Object Pool for transient resources (Textures and Buffers).
    * `acquire(textureDesc / bufferDesc)`: Returns a managed resource. Prevents memory leaks and descriptor exhaustion.
    * `garbageCollect(frame)`: Automatically frees VRAM and descriptors for unused resources after 3 frames of inactivity.
* **`graphics::stagingManager`**
    * Uses `UpdateSubresources` to properly align and swizzle geometry and texture data into VRAM.

## 5. High-Level Rendering (Implementation)
*(The concrete pipeline assembling the frame)*

* **`graphics::dx12Renderer`**
    * Coordinates the `renderGraph` and `renderTargetManager`.
    * Implements a **Hybrid Pipeline** allowing runtime toggling between Classic IA rendering and Bindless Vertex Pulling.
* **[NEW] Compute Tessellation Pass**
    * Submits `compute_tess.hlsl` to dynamically subdivide and spherize standard mesh data into a raw UAV buffer (144 vertices, 48 bytes each).
* **`graphics::staticMesh` & `graphics::cubeMesh`**
    * Abstracts `gpuBuffer` creation for Vertex and Index arrays.
    * **[UPDATED]** Registers raw buffers into the `bindlessRegistry` as `StructuredBuffer` SRVs to enable GPU-driven vertex pulling.