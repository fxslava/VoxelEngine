# Technical Specification: Render Graph System (v1.0)

## 1. Overview
[cite_start]The Render Graph is a high-level task-based scheduling system designed to manage frame resources, handle automatic synchronization (barriers), and optimize memory aliasing[cite: 1, 3]. [cite_start]It decouples the declaration of rendering passes from their execution, allowing for a simplified API and efficient GPU utilization[cite: 1, 2].

## 2. Core Components

### 2.1 Pass Declaration (`renderGraph::addPass`)
[cite_start]Each pass is defined by two functional lambdas[cite: 1]:
1.  [cite_start]**Setup Phase**: Executed on the CPU to declare resource dependencies (Reads/Writes)[cite: 1, 2].
2.  [cite_start]**Execution Phase**: Executed during graph traversal to record actual D3D12 commands into a command list[cite: 1].

### 2.2 Resource Management (`rgHandle.h`)
The system uses lightweight handles to track resources within the graph:
* [cite_start]**`rgResourceHandle`**: A virtual handle representing a texture or buffer[cite: 3].
* [cite_start]**Transient Lifetime**: Resources are managed by the `renderTargetManager`, which handles pooling and garbage collection for resources not used for 3+ frames[cite: 4].

### 2.3 Resource Descriptions
* [cite_start]**`textureDesc`**: Defines dimensions, format, and optimized clear values[cite: 5].
* [cite_start]**`bufferDesc`**: Defines element count and stride, specifically supporting `StructuredBuffer` for Bindless access[cite: 6].

---

## 3. Resource Dependency & Synchronization (`rgBuilder.h`)
The `rgBuilder` is the primary interface for pass setup. [cite_start]It automatically translates high-level intents into `D3D12_RESOURCE_STATES`[cite: 2].

### 3.1 Pass Intents
* [cite_start]**`writeRenderTarget` / `writeDepthStencil`**: Transitions textures to `RENDER_TARGET` or `DEPTH_WRITE` states[cite: 2].
* [cite_start]**`writeCompute`**: Transitions a buffer or texture to `UNORDERED_ACCESS` (UAV)[cite: 2].
* [cite_start]**`readCompute`**: Transitions a resource to `NON_PIXEL_SHADER_RESOURCE` (SRV), enabling Bindless Vertex Pulling or Compute-to-Graphics data flow[cite: 2].
* [cite_start]**`setPresentState`**: Transitions the final back-buffer to the `PRESENT` state[cite: 2].

### 3.2 Automatic Barriers
[cite_start]The graph performs a "Topological Sort" and analyzes resource state transitions between passes[cite: 1]. It automatically inserts:
* [cite_start]**Transition Barriers**: Between different pass types (e.g., Compute-Write to Graphics-Read)[cite: 1].
* [cite_start]**UAV Barriers**: When multiple passes write to the same UAV to ensure data coherency[cite: 1].

---

## 4. Execution Workflow

1.  [cite_start]**Initialize**: Provide the `graphicsDevice` and `renderTargetManager` to the graph[cite: 1].
2.  [cite_start]**Add Passes**: Define the frame structure (Geometry, Compute, UI, etc.)[cite: 1].
3.  [cite_start]**Compile**: Validate the graph, perform resource aliasing, and build the barrier command list[cite: 1].
4.  [cite_start]**Execute**: Iterate through passes and call the execution lambdas with the current `d3d12CommandList`[cite: 1].
5.  [cite_start]**Clear/Collect**: Reset the graph state and trigger garbage collection on the resource manager[cite: 1, 4].

---

## 5. Architectural Benefits
* [cite_start]**Safety**: Prevents manual barrier errors and resource state mismatches[cite: 1, 2].
* [cite_start]**Efficiency**: Enables GPU-driven techniques (like our Tessellation pass) by managing UAV-to-SRV transitions seamlessly[cite: 1, 2].
* [cite_start]**Aliasing**: Reduces VRAM footprint by allowing independent passes to reuse the same memory regions for transient textures[cite: 4].