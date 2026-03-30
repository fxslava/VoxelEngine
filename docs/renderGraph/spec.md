# Technical Specification: Render Graph System (v1.1)

## 1. Overview
The Render Graph is a high-level, task-based scheduling system designed to manage frame resources, handle automatic synchronization (barriers), and optimize memory aliasing. It decouples the declaration of rendering passes from their execution, allowing for a simplified API and highly efficient GPU utilization.

## 2. Core Components

### 2.1 Pass Declaration (`renderGraph::addPass`)
Each pass is defined by two functional lambdas:
1.  **Setup Phase**: Executed on the CPU during graph initialization to declare resource dependencies (Reads/Writes) and allocate transient memory.
2.  **Execution Phase**: Executed during graph traversal to record actual D3D12 commands into a command list.

### 2.2 Resource Management (`rgHandle.h`)
The system uses lightweight handles to track resources within the graph safely:
* **`rgResourceHandle`**: A virtual handle representing a texture or buffer. It abstracts the underlying D3D12 resource pointer.
* **Transient Lifetime**: Resources are managed by the `renderTargetManager`, which handles memory pooling and garbage collection. Resources unused for 3+ frames are automatically released.

### 2.3 Resource Descriptions
* **`textureDesc`**: Defines dimensions, format, and optimized clear values for textures (e.g., G-Buffer targets).
* **`bufferDesc`**: Defines element count and stride. 
  > **Crucial Note:** When defining a `StructuredBuffer` for Bindless access, the stride must perfectly match the HLSL struct size (e.g., `sizeof(vertex)` or 48 bytes) to prevent memory overlap and data duplication across compute threads.

---

## 3. Resource Dependency & Synchronization (`rgBuilder.h`)
The `rgBuilder` is the primary interface for pass setup. It automatically translates high-level rendering intents into strict `D3D12_RESOURCE_STATES`.

### 3.1 Pass Intents
* **`writeRenderTarget` / `writeDepthStencil`**: Transitions textures to `RENDER_TARGET` or `DEPTH_WRITE` states.
* **`writeCompute`**: Transitions a buffer or texture to `UNORDERED_ACCESS` (UAV).
* **`readCompute`**: Transitions a resource from `UNORDERED_ACCESS` to `NON_PIXEL_SHADER_RESOURCE` (SRV). This is critical for enabling Bindless Vertex Pulling after dynamic geometry generation.
* **`setPresentState`**: Transitions the final back-buffer to the `PRESENT` state for the swapchain.

### 3.2 Automatic Barriers
The graph performs a "Topological Sort" and analyzes resource state transitions between passes. It automatically inserts:
* **Transition Barriers**: When a resource changes usage between passes (e.g., from Compute-Write to Graphics-Read, ensuring L2 caches are flushed).
* **UAV Barriers**: Inserted automatically when multiple consecutive passes write to or read from the same UAV to prevent race conditions and ensure data coherency.

---

## 4. Execution Workflow

1.  **Initialize**: Provide the `graphicsDevice` and `renderTargetManager` to the graph.
2.  **Add Passes**: Define the frame structure (e.g., Compute Tessellation, Geometry Pass, UI Pass, Present).
3.  **Compile**: Validate the graph, perform resource aliasing, and pre-build the barrier command list.
4.  **Execute**: Iterate through passes and invoke the execution lambdas with the current `d3d12CommandList`.
5.  **Clear/Collect**: Reset the graph state and trigger garbage collection on the resource manager to free stale transient memory.

---

## 5. Architectural Benefits
* **Safety & Stability**: Eradicates manual D3D12 barrier errors and resource state mismatches, which are the most common causes of GPU hangs.
* **GPU-Driven Ready**: Seamlessly supports advanced techniques like Compute Tessellation and GPU Culling by managing UAV-to-SRV transitions automatically.
* **VRAM Efficiency (Aliasing)**: Massively reduces the VRAM footprint by allowing independent, non-overlapping passes to reuse the same physical memory regions for transient textures and buffers.