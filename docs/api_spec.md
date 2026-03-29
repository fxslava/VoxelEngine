# DX12 Engine API Specification

**Current Version:** `v0.7.0`
**Date:** March 2026

## Revision History (Changelog)

* **`v0.7.0`** - *Frame Graph, Transient Resources & Global Bindless*
    * **[NEW]** **Render Graph Architecture:** Implemented a Lambda-based `renderGraph` and `rgBuilder` for declarative pass submission. Completely automates `D3D12_RESOURCE_BARRIER` generation and resource state tracking across frames.
    * **[NEW]** **Render Target Manager:** Created a transient resource pool (Level 1 Aliasing) for `gpuTexture` reuse. Encapsulates memory allocation and RTV/SRV descriptor caching based on lightweight `textureDesc` requests.
    * **[NEW]** **Global Root Signature:** Replaced PSO-specific root signatures with a single global bindless signature: Slot 0 (Root Constants), Slot 1 (SceneData CBV), Slot 2 (Unbounded SRV Table).
    * **[NEW]** **High-Level Engine Abstractions:** Decoupled game logic from the renderer. Introduced `core::camera`, `core::transform`, and `graphics::staticMesh` (with `cubeMesh` derived implementation).
    * **[NEW]** **UTF-8 Everywhere:** Standardized all resource naming across the engine to use `std::string`. Introduced Win32-based `core::stringToWstring` converter to safely bridge with the DX12 API.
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
    * **[NEW]** `stringToWstring(str)`: Safe UTF-8 to UTF-16 conversion for DX12 debug names.
* **`core::DebugRegistry` & `core::DebugVariable`**
    * Centralized registry for global developer variables using Self-Registration.
* **[NEW] `core::camera` & `core::transform`**
    * Encapsulates 3D spatial math, FOV, Aspect Ratio, and generates `View`, `Projection`, and `Model` (`XMMATRIX`) data for the `SceneData` Constant Buffer.

## 2. Device Module
*(Encapsulates hardware initialization, swapchain, and core rendering surfaces)*

* **`graphics::graphicsDevice`**
    * Core hardware wrapper. Owns DXGI Factory, ID3D12Device, SwapChain, Main Queue, and Global Descriptor Heaps.

## 3. Command & Pipeline Module
*(Abstracts GPU queues, command lists, and render graphs)*

* **`graphics::d3d12CommandList`**
    * `transitionBarrier(...)`: Smart barrier that tracks resource states automatically.
* **[NEW] `graphics::renderGraph` & `graphics::rgBuilder`**
    * Lambda-based execution graph. Separates `Setup` (virtual resource declaration) from `Execute` (command recording).
    * Dynamically calculates `TRANSITION` barriers based on physical resource states tracking.
* **[NEW] Global Root Signature**
    * Unified `ID3D12RootSignature` used across all PSOs. Eliminates state-thrashing by mapping Slot 0 to Constants, Slot 1 to CBV, and Slot 2 to an Unbounded SRV Table.

## 4. Resource & Memory Module
*(Manages GPU memory, states, and transient pools)*

* **`graphics::gpuTexture`** (inherits `gpuResource`)
    * Encapsulates 2D Texture and Depth Buffer creation, strictly binding `D3D12MA::Allocation`.
    * **[UPDATED]** Uses `std::string` for naming, converted to `LPCWSTR` internally.
* **[NEW] `graphics::renderTargetManager`**
    * Level 1 Object Pool for transient textures.
    * `acquire(textureDesc)`: Returns a `managedRenderTarget` containing memory, RTV, and SRV handles. Prevents memory leaks and descriptor exhaustion.
    * `garbageCollect(frame)`: Automatically frees VRAM and descriptors for unused resources.
* **`graphics::stagingManager`**
    * `uploadTexture(...)`: Uses `UpdateSubresources` from Agility SDK to properly align and swizzle 2D texture data into VRAM.

## 5. High-Level Rendering (Implementation)
*(The concrete pipeline assembling the frame)*

* **`graphics::dx12Renderer`**
    * Coordinates the `renderGraph` and `renderTargetManager`.
    * Submits 4 default passes: `Geometry_Pass` (MRT), `Debug_Copy_Pass`, `UI_Pass`, `Present_Pass`.
* **[NEW] `graphics::staticMesh` & `graphics::cubeMesh`**
    * Abstracts `gpuBuffer` creation for Vertex and Index arrays. Exposes `draw(cmdList)` to hide internal DX12 API calls from the rendering loop.