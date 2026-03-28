# DX12 Engine API Specification

**Current Version:** `v0.5.0`
**Date:** March 2026

## Revision History (Changelog)

* **`v0.5.0`** - *Bindless Rendering, Texturing & Agility SDK*
    * **[NEW]** Transitioned to **Bindless Architecture** (Shader Model 5.1). Replaced individual descriptor binding with a global SRV descriptor heap and indexing via Root Constants.
    * **[NEW]** Integrated **DirectX 12 Agility SDK** (v1.614.0) via CMake/NuGet for access to modern DX12 features and isolated modular headers (`d3dx12.h`).
    * **[NEW]** Introduced `gpuTexture` class encapsulating `D3D12MA::Allocation` for Depth-Stencil and 2D textures, preventing memory aliasing and leaks.
    * **[NEW]** Upgraded `stagingManager` with `uploadTexture` using `UpdateSubresources` for correct swizzled texture memory alignment.
    * **[NEW]** Added global SRV Heap management to `graphicsDevice` and updated `d3d12CommandList` to support binding descriptor heaps and descriptor tables.
* **`v0.4.0`** - *Memory Management & Profiling*
    * Integrated `D3D12MemoryAllocator` (D3D12MA) replacing manual `CreateCommittedResource` allocations.
    * Added GPU event markers (`WinPixEventRuntime`) for logical frame grouping.
    * Integrated RenderDoc In-App API allowing programmatic frame capture.
* **`v0.3.0`** - *3D Geometry, Resize & Stability*
    * Implemented SwapChain resizing logic.
    * Added Device Lost (TDR) recovery protocol.
    * Added Index Buffer support.
* **`v0.2.0`** - *Hardware Abstraction & Depth Buffer*
    * Extracted `graphicsDevice` and `graphicsSettings`.
    * Added Depth-Stencil Buffer (DSV).
* **`v0.1.0`** - *Initial Architecture Baseline*
    * Defined Core, Command, Resource, and Pipeline modules.

---

## 1. Core Module
*(Handles OS interactions and the high-level application loop)*

* **`core::window`**
    * `initialize(...)`: Creates a Win32 window and binds the object instance.
    * `run(iRenderer* renderer)`: Message pump and render loop.
    * `getHandle()`: Returns `HWND`.
* **`core::iRenderer`**
    * Abstract interface for graphics backends (`initialize`, `destroy`).
    * `bool render()`: Returns `false` if the device is lost.
    * `void resize(int width, int height)`: Rebuilds render targets and viewports.

## 2. Device Module
*(Encapsulates hardware initialization, swapchain, and core rendering surfaces)*

* **`graphics::graphicsSettings`**
    * Struct containing engine configuration: `width`, `height`, `vsync`, `fullscreen`, `frameCount`.
* **`graphics::graphicsDevice`**
    * Core hardware wrapper. Owns DXGI Factory, ID3D12Device, SwapChain, Main Queue, and Global Descriptor Heaps.
    * `initialize(HWND, const graphicsSettings&)`: Bootstraps DX12, initializes `D3D12MA`, creates SwapChain. **[NEW]** Initializes global Shader-Visible SRV Heap for Bindless rendering.
    * `bool present()`: Submits the frame to the screen. 
    * `void resize(int width, int height)`: Safely resizes the DXGI SwapChain.
    * `flush()`: Synchronously flushes the main GPU queue.
    * *Getters*: `getNativeDevice()`, `getSwapChain()`, `getMainQueue()`, `getFrameIndex()`, `getAllocator()`.
    * *Depth Getters*: `getDsvHandle()`, `getDepthFormat()`.
    * **[NEW]** *Bindless Getters*: `getSrvHeap()` returns the global `poolDescriptorAllocator` for textures.

## 3. Command Module
*(Abstracts GPU queues, command lists, and fence synchronization)*

* **`graphics::d3d12CommandQueue`**
    * `initialize(...)`, `executeCommandList(...)`, `flush()`.
* **`graphics::d3d12CommandList`**
    * `reset(uint32_t frameIndex)`, `close()`.
    * `transitionBarrier(...)`: Smart barrier that tracks resource states automatically.
    * `clearRenderTarget(...)`, `clearDepthStencil(...)`.
    * `setRenderTarget(...)`: Binds Render Target and optional Depth Stencil View.
    * `setVertexBuffers(...)`, `setIndexBuffer(...)`, `drawInstanced(...)`, `drawIndexedInstanced(...)`.
    * `beginEvent(...)`, `endEvent(...)`, `setMarker(...)`: Profiling events.
    * **[NEW]** *Bindless & Root Signature API*:
        * `setDescriptorHeaps(...)`: Binds the global `SHADER_VISIBLE` heap.
        * `setGraphicsRootConstantBufferView(...)`.
        * `setGraphicsRoot32BitConstant(...)`: Passes root constants (e.g., Material/Texture Index).
        * `setGraphicsRootDescriptorTable(...)`: Binds unbounded descriptor arrays.

## 4. Resource & Memory Module
*(Manages GPU memory, states, and data streaming)*

* **`graphics::gpuResource`**
    * Base class tracking `ID3D12Resource`, `D3D12_RESOURCE_STATES`, and `D3D12MA::Allocation`.
    * `attach(...)`: Wraps an external resource (e.g., SwapChain backbuffers).
* **`graphics::gpuBuffer`** (inherits `gpuResource`)
    * `create(...)`: Creates optimized buffers via sub-allocation.
* **[NEW] `graphics::gpuTexture`** (inherits `gpuResource`)
    * Encapsulates 2D Texture and Depth Buffer creation, strictly binding `D3D12MA::Allocation` to prevent memory aliasing.
    * `createDepth(...)`: Allocates memory and creates a texture with `D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL`.
    * `createTexture2D(...)`: Allocates memory for standard textures (Albedo, Normal, etc.).
* **`graphics::dynamicBufferManager`**
    * Ring buffer allocator for `UPLOAD` memory (streaming MVP Matrices).
* **`graphics::stagingManager`**
    * Manages CPU-to-GPU memory transfers.
    * `uploadBuffer(...)`: Uses `CopyBufferRegion` for geometry.
    * **[NEW]** `uploadTexture(...)`: Uses `UpdateSubresources` from Agility SDK to properly align and swizzle 2D texture data into VRAM. Transitions to `PIXEL_SHADER_RESOURCE`.
    * `submitAndWait()`: Executes the copy queue and flushes.

## 5. Descriptor Allocators
*(Manages DX12 Descriptor Heaps via SOLID Interface Segregation)*

* **`graphics::poolDescriptorAllocator`**
    * Free-List allocator. **[NEW]** Now supports `SHADER_VISIBLE` flag for the global Bindless SRV array.
* **`graphics::linearDescriptorAllocator`**
    * Bump allocator for Per-Frame/Volatile resources.

## 6. Pipeline & Shader Module
*(Builders and Caches for complex DX12 state objects)*

* **`graphics::shaderCache`** & **`graphics::shaderReflector`**
    * `getOrCompile(...)`: Compiles HLSL to bytecode. **[NEW]** Now defaults to Shader Model 5.1 (`vs_5_1`, `ps_5_1`) and enables Unbounded Descriptor Tables via compile flags.
* **`graphics::rootSignatureBuilder`**
    * Fluent API for Root Signatures.
    * **[NEW]** Supports `addStaticSampler()` for texture filtering.
    * **[NEW]** Supports Bindless layouts via `addConstants()` and `addDescriptorRange()` with `UINT_MAX` (Unbounded Arrays).
* **`graphics::graphicsPsoBuilder`**
    * Fluent API for `ID3D12PipelineState` with safe defaults.