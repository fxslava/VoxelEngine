# DX12 Engine API Specification

**Current Version:** `v0.1.0`
**Date:** March 2026

## Revision History (Changelog)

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
    * `initialize(...)`: Creates a Win32 window.
    * `run(iRenderer* renderer)`: Message pump and render loop execution.
    * `getHandle()`: Returns `HWND`.
* **`core::iRenderer`**
    * Abstract interface for graphics backends (`initialize`, `render`, `destroy`).

## 2. Command Module
*(Abstracts GPU queues, command lists, and fence synchronization)*

* **`graphics::d3d12CommandQueue`**
    * `initialize(...)`: Sets up the queue and internal `ID3D12Fence`.
    * `executeCommandList(...)`: Submits command list to the GPU.
    * `flush()`: Blocks CPU until all previous GPU commands are complete.
* **`graphics::d3d12CommandList`**
    * `reset(uint32_t frameIndex)`, `close()`: Manages recording state.
    * `transitionBarrier(gpuResource* resource, D3D12_RESOURCE_STATES stateAfter)`: Smart barrier that tracks resource states automatically and applies transitions only when necessary.
    * `setRenderTarget(...)`, `setGraphicsRootConstantBufferView(...)`, `setVertexBuffers(...)`, `drawInstanced(...)`.

## 3. Resource & Memory Module
*(Manages GPU memory, states, and data streaming)*

* **`graphics::gpuResource`**
    * Base class tracking `ID3D12Resource` and `D3D12_RESOURCE_STATES`.
    * `attach(...)`: Wraps an external resource (e.g., SwapChain backbuffers).
* **`graphics::gpuBuffer`** (inherits `gpuResource`)
    * `create(...)`: Creates committed linear buffers (Vertex/Index).
    * `map()`, `unmap()`: CPU read/write access.
* **`graphics::dynamicBufferManager`**
    * Ring buffer allocator for `UPLOAD` memory.
    * `initialize(...)`: Allocates a large persistent memory chunk per frame.
    * `reset(uint32_t frameIndex)`: Resets allocation offset per frame (call at the start of the render loop).
    * `allocate(..., size_t alignment = 256)`: Returns `dynamicAllocation` (CPU/GPU addresses) for per-frame data streaming (e.g., MVP Matrices).

## 4. Descriptor Allocators
*(Manages DX12 Descriptor Heaps via SOLID Interface Segregation)*

* **`graphics::poolDescriptorAllocator`**
    * Free-List allocator for Persistent resources (RTVs, DSVs, static textures).
    * `allocate()`, `free(descriptorHandle)`.
* **`graphics::linearDescriptorAllocator`**
    * Bump allocator for Per-Frame/Volatile resources.
    * `allocate(uint32_t count)`, `reset()`.

## 5. Pipeline & Shader Module
*(Builders and Caches for complex DX12 state objects)*

* **`graphics::shaderCache`** & **`graphics::shaderReflector`**
    * `getOrCompile(...)`: Compiles HLSL to bytecode and caches it by string name.
    * `reflect(...)`: Extracts reflection metadata (bound resources, registers) from bytecode.
* **`graphics::rootSignatureBuilder`**
    * Fluent API: `addConstants()`, `addConstantBufferView()`, `beginDescriptorTable()...endDescriptorTable()`, `build()`.
* **`graphics::graphicsPsoBuilder`**
    * Fluent API for `ID3D12PipelineState` with safe defaults (Solid fill, Backface culling).
    * `setRootSignature()`, `setVertexShader()`, `setInputLayout()`, `build()`.