# Technical Specification: DX12 Bindless Engine Architecture (v1.2)

## 1. Overview
The engine is built upon three foundational pillars: a high-level **Render Graph** for task-based GPU scheduling, a **Data-Oriented ECS** (EnTT) for cache-friendly scene management, and an **Asynchronous Asset Pipeline** for lock-free background resource loading. This architecture decouples data ownership from data processing, ensuring maximum CPU/GPU parallelism.

## 2. Render Graph System
The Render Graph handles automatic synchronization (barriers) and optimizes memory aliasing. It decouples the declaration of rendering passes from their execution.

### 2.1 Pass Declaration (`renderGraph::addPass`)
* **Setup Phase**: Executed on the CPU. Declares resource dependencies (Reads/Writes) and allocates transient memory.
* **Execution Phase**: Executed during graph traversal to record D3D12 commands into a command list.

### 2.2 Transient Resource Management
Resources unused for 3+ frames are automatically released by the `renderTargetManager`. The graph automatically inserts `Transition` and `UAV` barriers by performing a topological sort of resource intents (e.g., `writeCompute`, `readCompute`).

---

## 3. Asset & Resource Pipeline (New in v1.2)
The `AssetManager` acts as the sole owner of all physical GPU memory (VRAM) related to static meshes and textures. It is designed to never block the main render loop.

### 3.1 Universal Resource Identifier (URI)
Resources are requested via semantic URI strings (e.g., `file://assets/model.gltf`, `sys://textures/fallback`, `proc://terrain/chunk_1`). 
* **StringID Hashing**: URIs are hashed into a `uint64_t` upon request for nanosecond $O(1)$ cache lookups via `core::hash_combine`.

### 3.2 Asynchronous Loading & Lock-Free Transfer
1.  **Background Threads**: Parsing of PNGs (`stb_image`) and glTF files (`cgltf`) happens entirely in background `std::thread` workers. Raw bytes are extracted into CPU memory.
2.  **GPUUploadTask**: Completed data is pushed to a thread-safe `uploadQueue`.
3.  **Main Thread Injection**: Once per frame, `AssetManager::update()` pops tasks, uploads data to VRAM via the `stagingManager`, and atomically swaps the Bindless indices. This creates a seamless "pop-in" effect without frame stutter.

### 3.3 Lifecycle & Garbage Collection
* **Reference Counting**: The manager issues `std::shared_ptr<AssetHandle>`.
* **Garbage Collection**: Periodically, the manager scans the cache. If `use_count() == 1` (meaning no ECS component holds the handle), the raw `gpuBuffer` and `gpuTexture` instances are destroyed, freeing VRAM instantly.

---

## 4. Data-Oriented Design & ECS
Object-Oriented approaches (like `virtual draw()` methods) are strictly avoided in the hot path. 

### 4.1 Structural Polymorphism
Entities hold pure data structures (PODs). The renderer avoids branch misprediction by querying dense memory arrays:
* **`MeshComponent`**: Holds Bindless SRV indices (`vbSrvIndex`, `ibSrvIndex`) and physical D3D12 Views (`vbView`, `ibView` for Classic IA fallback).
* **Pass Filtering**: Render passes explicitly filter entities based on their `RenderPipeline` enum (e.g., `ClassicIA` vs `BindlessTessellation`). This completely prevents buffer overflows in Compute shaders.