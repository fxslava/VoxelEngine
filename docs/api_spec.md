# DX12 Engine API Specification

**Current Version:** `v0.6.0`
**Date:** March 2026

## Revision History (Changelog)

* **`v0.6.0`** - *Deferred Rendering, ImGui & Debug Infrastructure*
    * **[NEW]** Transitioned to **Deferred Rendering** architecture. Implemented G-Buffer generation pass with Multiple Render Targets (MRT) for Albedo and Normal data.
    * **[NEW]** Integrated **Dear ImGui** (Docking branch) for real-time developer UI, fully bound to the DX12 Bindless SRV heap and Win32 message pump.
    * **[NEW]** Created `DebugRegistry` and `DebugVariable` system using the Self-Registering Objects pattern. Supports dynamic generation of ImGui interfaces for `bool`, `int`, `float`, `std::string`, and untyped enums (`EnumData`).
    * **[NEW]** Introduced `DX_CHECK` macro (`core::dxHelper`) for robust HRESULT validation, integrated with `ID3D12InfoQueue` to automatically break the debugger on critical API violations.
    * **[UPDATED]** Upgraded `gpuTexture` creation to support `D3D12_RESOURCE_FLAGS` (e.g., `ALLOW_RENDER_TARGET`) and optimized `D3D12_CLEAR_VALUE` to eliminate DX12 execution warnings.
* **`v0.5.0`** - *Bindless Rendering, Texturing & Agility SDK*
    * Transitioned to **Bindless Architecture** (Shader Model 5.1). Replaced individual descriptor binding with a global SRV descriptor heap and indexing via Root Constants.
    * Integrated **DirectX 12 Agility SDK** (v1.614.0) via CMake/NuGet for access to modern DX12 features and isolated modular headers (`d3dx12.h`).
    * Introduced `gpuTexture` class encapsulating `D3D12MA::Allocation` for Depth-Stencil and 2D textures, preventing memory aliasing and leaks.
    * Upgraded `stagingManager` with `uploadTexture` using `UpdateSubresources` for correct swizzled texture memory alignment.
    * Added global SRV Heap management to `graphicsDevice` and updated `d3d12CommandList` to support binding descriptor heaps and descriptor tables.
* **`v0.4.0`** - *Memory Management & Profiling*
    * Integrated `D3D12MemoryAllocator` (D3D12MA) replacing manual `CreateCommittedResource` allocations.
    * Added GPU event markers (`WinPixEventRuntime`) for logical frame grouping.
* **`v0.3.0`** - *3D Geometry, Resize & Stability*
    * Implemented SwapChain resizing logic.
* **`v0.2.0`** - *Hardware Abstraction & Depth Buffer*
* **`v0.1.0`** - *Initial Architecture Baseline*

---

## 1. Core Module
*(Handles OS interactions, the high-level application loop, and global state)*

* **`core::window`**
    * `initialize(...)`: Creates a Win32 window and binds the object instance.
    * `run(iRenderer* renderer)`: Message pump and render loop. **[UPDATED]** Intercepts inputs for ImGui via `ImGui_ImplWin32_WndProcHandler`.
* **`core::iRenderer`**
    * Abstract interface for graphics backends (`initialize`, `destroy`, `render`, `resize`).
* **[NEW] `core::dxHelper`**
    * `DX_CHECK(hr)`: Macro that intercepts `HRESULT` errors, resolves human-readable system messages, and dumps file/line details before throwing `std::runtime_error`.
* **[NEW] `core::DebugRegistry` & `core::DebugVariable`**
    * Centralized registry for global developer variables using Self-Registration.
    * Supports `bool`, `int`, `float`, `string`, and `EnumData` (for combo boxes).
    * `renderImGui()`: Automatically traverses registered variables and generates functional ImGui widgets.

## 2. Device Module
*(Encapsulates hardware initialization, swapchain, and core rendering surfaces)*

* **`graphics::graphicsDevice`**
    * Core hardware wrapper. Owns DXGI Factory, ID3D12Device, SwapChain, Main Queue, and Global Descriptor Heaps.
    * `initialize(...)`: Bootstraps DX12, initializes `D3D12MA`, creates SwapChain. **[UPDATED]** Now configures `ID3D12InfoQueue` to explicitly break the debugger on `ERROR` and `CORRUPTION` severities.

## 3. Command Module
*(Abstracts GPU queues, command lists, and fence synchronization)*

* **`graphics::d3d12CommandList`**
    * `transitionBarrier(...)`: Smart barrier that tracks resource states automatically.
    * `clearRenderTarget(...)`: **[UPDATED]** Now respects optimized clear values provided during resource creation.
    * `setGraphicsRootDescriptorTable(...)`: Binds unbounded descriptor arrays.

## 4. Resource & Memory Module
*(Manages GPU memory, states, and data streaming)*

* **`graphics::gpuTexture`** (inherits `gpuResource`)
    * Encapsulates 2D Texture and Depth Buffer creation, strictly binding `D3D12MA::Allocation`.
    * `createTexture2D(...)`: **[UPDATED]** Now accepts `D3D12_RESOURCE_FLAGS` (to allow MRT) and `D3D12_CLEAR_VALUE` for highly optimized render target clearing operations.
* **`graphics::stagingManager`**
    * `uploadTexture(...)`: Uses `UpdateSubresources` from Agility SDK to properly align and swizzle 2D texture data into VRAM.

## 5. Renderer Application (Implementation)
*(The concrete pipeline assembling the frame)*

* **`graphics::dx12Renderer`**
    * **[NEW]** *G-Buffer Pass*: Records Albedo (`R8G8B8A8_UNORM`) and Normal (`R8G8B8A8_UNORM`) data into distinct Render Targets simultaneously via MRT.
    * **[NEW]** *Debug View Pass*: Uses `CopyResource` to selectively blit G-Buffer textures directly to the SwapChain BackBuffer based on developer `DebugVariable` selection.
    * **[NEW]** *UI Pass*: Hosts the `ImGui::Render()` payload over the final composed frame.