# DX12 Engine API Specification

**Current Version:** `v0.4.0`
**Date:** March 2026

## Revision History (Changelog)

* **`v0.4.0`** - *Memory Management & Profiling*
    * **[NEW]** Integrated `D3D12MemoryAllocator` (D3D12MA) replacing manual `CreateCommittedResource` allocations to prevent OS limits and reduce fragmentation.
    * **[NEW]** Added GPU event markers (`WinPixEventRuntime`) for logical frame grouping in PIX and RenderDoc (`beginEvent`, `endEvent`, `setMarker`).
    * **[NEW]** Integrated RenderDoc In-App API allowing programmatic frame capture via `startCapture()` and `endCapture()`.
    * **[NEW]** Added debug naming capabilities for GPU memory blocks (`setName()`) for easier profiling.
* **`v0.3.0`** - *3D Geometry, Resize & Stability*
    * Implemented SwapChain resizing logic (`resize` methods in `graphicsDevice` and `iRenderer`).
    * Added Device Lost (TDR) recovery protocol; `present()` and `render()` now return `bool` to signal `DXGI_ERROR_DEVICE_REMOVED`.
    * Added Index Buffer support (`setIndexBuffer`, `drawIndexedInstanced`) to the Command Module.
    * Upgraded geometry pipeline to support 3D MVP matrix streaming and indexed rendering (3D Cube).
* **`v0.2.0`** - *Hardware Abstraction & Depth Buffer*
    * Extracted `graphicsDevice` to encapsulate Device, DXGI Factory, SwapChain, and Main Queue.
    * Introduced `graphicsSettings` for window and render configuration (resolution, VSync, double/triple buffering).
    * Added Depth-Stencil Buffer (DSV) creation and management to `graphicsDevice`.
    * Updated `d3d12CommandList` with `clearDepthStencil` and combined `setRenderTarget` with optional DSV support.
    * Fixed `graphicsPsoBuilder` to include proper default states for Depth-Stencil testing (`DepthWriteMask`, `DepthFunc`).
* **`v0.1.0`** - *Initial Architecture Baseline*
    * Defined Core Module (`window`, `iRenderer`).
    * Defined Command Module (`d3d12CommandQueue`, `d3d12CommandList`) with smart barriers.
    * Introduced Resource Module (`gpuResource`, `gpuBuffer`, `dynamicBufferManager`).
    * Added Descriptor Allocators (`poolDescriptorAllocator`, `linearDescriptorAllocator`).
    * Added Pipeline & Shader systems (`shaderCache`, `shaderReflector`, `rootSignatureBuilder`, `graphicsPsoBuilder`).

---

## 1. Core Module
*(Handles OS interactions and the high-level application loop)*

* **`core::window`**
    * `initialize(...)`: Creates a Win32 window and binds the object instance for message routing (`GWLP_USERDATA`).
    * `run(iRenderer* renderer)`: Message pump and render loop execution with built-in Device Lost recovery trigger.
    * `getHandle()`: Returns `HWND`.
* **`core::iRenderer`**
    * Abstract interface for graphics backends (`initialize`, `destroy`).
    * `bool render()`: Returns `false` if the device is lost.
    * `void resize(int width, int height)`: Rebuilds render targets and viewports upon window resize.

## 2. Device Module
*(Encapsulates hardware initialization, swapchain, and core rendering surfaces)*

* **`graphics::graphicsSettings`**
    * Struct containing engine configuration: `width`, `height`, `vsync`, `fullscreen`, `frameCount`.
* **`graphics::graphicsDevice`**
    * Core hardware wrapper ensuring Single Responsibility (owns DXGI Factory, ID3D12Device, SwapChain, and Main Queue).
    * `initialize(HWND, const graphicsSettings&)`: Bootstraps DX12, enables debug layers, creates SwapChain and Depth Buffer. **[NEW]** Initializes `D3D12MA` Allocator and hooks RenderDoc API.
    * `bool present()`: Submits the frame to the screen. Returns `false` on `DXGI_ERROR_DEVICE_REMOVED`.
    * `void resize(int width, int height)`: Safely resizes the DXGI SwapChain and rebuilds the Depth Buffer.
    * `flush()`: Synchronously flushes the main GPU queue.
    * **[NEW]** `void startCapture()`, `void endCapture()`: Programmatically triggers frame capture via RenderDoc In-App API.
    * *Getters*: `getNativeDevice()`, `getSwapChain()`, `getMainQueue()`, `getFrameIndex()`.
    * *Depth Getters*: `getDsvHandle()`, `getDepthFormat()` (Exposes Depth-Stencil properties safely to the renderer).
    * **[NEW]** *Memory Getters*: `getAllocator()` returns the underlying `D3D12MA::Allocator`.

## 3. Command Module
*(Abstracts GPU queues, command lists, and fence synchronization)*

* **`graphics::d3d12CommandQueue`**
    * `initialize(...)`: Sets up the queue and internal `ID3D12Fence`.
    * `executeCommandList(...)`: Submits command list to the GPU.
    * `flush()`: Blocks CPU until all previous GPU commands are complete.
* **`graphics::d3d12CommandList`**
    * `reset(uint32_t frameIndex)`, `close()`: Manages recording state.
    * `transitionBarrier(...)`: Smart barrier that tracks resource states automatically.
    * `clearRenderTarget(...)`, `clearDepthStencil(...)`.
    * `setRenderTarget(...)`: Binds Render Target and optional Depth Stencil View.
    * `setGraphicsRootConstantBufferView(...)`, `setVertexBuffers(...)`, `drawInstanced(...)`.
    * `setIndexBuffer(const D3D12_INDEX_BUFFER_VIEW* view)`: Binds an index buffer to the Input Assembler.
    * `drawIndexedInstanced(...)`: Issues an indexed draw call.
    * **[NEW]** Profiling Events: `beginEvent(r, g, b, name)`, `endEvent()`, `setMarker(r, g, b, name)` abstracting `WinPixEventRuntime`.

## 4. Resource & Memory Module
*(Manages GPU memory, states, and data streaming)*

* **`graphics::gpuResource`**
    * Base class tracking `ID3D12Resource` and `D3D12_RESOURCE_STATES`.
    * **[NEW]** Manages `D3D12MA::Allocation` lifecycle.
    * `attach(...)`: Wraps an external resource (e.g., SwapChain backbuffers).
    * **[NEW]** `setName(const std::wstring&)`: Assigns debug names to native resource and D3D12MA block.
* **`graphics::gpuBuffer`** (inherits `gpuResource`)
    * **[NEW]** `create(...)`: Signature updated to accept `D3D12MA::Allocator*`. Creates optimized buffers via sub-allocation.
    * `map()`, `unmap()`: CPU read/write access.
* **`graphics::dynamicBufferManager`**
    * Ring buffer allocator for `UPLOAD` memory.
    * `initialize(...)`: Allocates a large persistent memory chunk per frame.
    * `reset(uint32_t frameIndex)`: Resets allocation offset per frame (call at the start of the render loop).
    * `allocate(..., size_t alignment = 256)`: Returns `dynamicAllocation` (CPU/GPU addresses) for per-frame data streaming (e.g., MVP Matrices).

## 5. Descriptor Allocators
*(Manages DX12 Descriptor Heaps via SOLID Interface Segregation)*

* **`graphics::poolDescriptorAllocator`**
    * Free-List allocator for Persistent resources (RTVs, DSVs, static textures).
    * `allocate()`, `free(descriptorHandle)`.
* **`graphics::linearDescriptorAllocator`**
    * Bump allocator for Per-Frame/Volatile resources.
    * `allocate(uint32_t count)`, `reset()`.

## 6. Pipeline & Shader Module
*(Builders and Caches for complex DX12 state objects)*

* **`graphics::shaderCache`** & **`graphics::shaderReflector`**
    * `getOrCompile(...)`: Compiles HLSL to bytecode and caches it by string name.
    * `reflect(...)`: Extracts reflection metadata (bound resources, registers) from bytecode.
* **`graphics::rootSignatureBuilder`**
    * Fluent API: `addConstants()`, `addConstantBufferView()`, `beginDescriptorTable()...endDescriptorTable()`, `build()`.
* **`graphics::graphicsPsoBuilder`**
    * Fluent API for `ID3D12PipelineState` with safe defaults (Solid fill, Backface culling, proper Depth defaults).
    * `setRootSignature()`, `setVertexShader()`, `setInputLayout()`, `setDepthStencilFormat()`, `build()`.