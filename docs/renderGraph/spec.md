# Technical Specification: Render Graph (v1.1)
**Date:** April 2026
**Status:** Production — Smart Linear Barrier List

---

## 1. Overview

The Render Graph provides declarative GPU pass submission with automatic `D3D12_RESOURCE_BARRIER` generation. It decouples resource dependency declaration (Setup phase) from GPU command recording (Execute phase), and manages transient VRAM allocation through the `renderTargetManager` pool.

**What it is:** A smart linear barrier list with resource pooling.
**What it is not:** A true DAG with topological sort, pass culling, or VRAM lifetime aliasing. These are tracked in `tech_debt.md`.

---

## 2. Core Concepts

### 2.1 Virtual Resources

A virtual resource is a named logical resource declared during the Setup phase. It maps to a physical `gpuTexture` or `gpuBuffer` during `compile()`.

```cpp
struct VirtualResource {
    std::string name;
    bool isBuffer;
    textureDesc tDesc;   // used if !isBuffer
    bufferDesc  bDesc;   // used if isBuffer
    bool isImported;     // true for BackBuffer / pre-existing resources
    gpuResource* physicalResource;
    D3D12_RESOURCE_STATES currentState;
};
```

Resources fall into two categories:

**Transient** — declared via `createTexture` or `createBuffer`. Physical memory is acquired from `renderTargetManager` during `compile()` and released during `clear()`. VRAM is pooled and reused across frames.

**Imported** — declared via `importResource`. Physical resource pointer is provided externally (e.g., swapchain BackBuffer, depth buffer from `graphicsDevice`). The graph manages state transitions but does not own memory.

**Persistent** — declared via `createPersistentTexture`. Backed by a named persistent slot in `renderTargetManager`. Not released on `clear()`. Used for TAA history buffers and similar cross-frame resources.

### 2.2 Pass Record

Each call to `addPass<PassData>(name, setupFn, executeFn)` produces a `PassRecord` that stores:

- Pointer to the typed `rgPass<PassData>` object containing the execute lambda.
- Dependency lists populated during setup: `reads`, `writesRtv`, `readsDepth`, `writesDepth`, `writesCopyDst`, `readsCopySrc`, `presents`, `readsCompute`, `writesCompute`.
- `autoBarriers`: the `D3D12_RESOURCE_BARRIER` array computed by `compile()`.

---

## 3. Lifecycle

### 3.1 Setup Phase

The setup lambda receives an `rgBuilder&` and a `PassData&`. It declares resource dependencies without recording any GPU commands.

```cpp
graph.addPass<MyData>("GeometryPass",
    [&](rgBuilder& builder, MyData& data) {
        // Create / import virtual resources
        data.gbuffer = builder.createTexture("GBuffer_Albedo", desc);
        data.depth   = builder.importResource("DepthBuffer", depthTex, D3D12_RESOURCE_STATE_DEPTH_WRITE);

        // Declare intents
        builder.writeRenderTarget(data.gbuffer, /*clear=*/true);
        builder.writeDepthStencil(data.depth);
    },
    [](const MyData& data, rgExecutionContext& ctx, d3d12CommandList& cmd) {
        // Record GPU commands here
    }
);
```

### 3.2 Compile Phase (`renderGraph::compile()`)

Executed once per frame before `execute()`. Steps:

1. **Resource Allocation:** For each non-imported virtual resource with no physical backing, calls `renderTargetManager::acquire(textureDesc)` or `acquireBuffer(bufferDesc)`.

2. **Barrier Generation:** For each `PassRecord`, iterates dependency lists in declaration order and emits the minimal transition to bring the resource into the required state:

| Intent | Required State |
|---|---|
| `read` | `PIXEL_SHADER_RESOURCE` |
| `writeRenderTarget` | `RENDER_TARGET` |
| `writeDepthStencil` | `DEPTH_WRITE` |
| `readDepthStencil` | `DEPTH_WRITE` |
| `readCopySrc` | `COPY_SOURCE` |
| `writeCopyDest` | `COPY_DEST` |
| `setPresentState` | `PRESENT` |
| `readCompute` | `NON_PIXEL_SHADER_RESOURCE` |
| `writeCompute` | `UNORDERED_ACCESS` |

A `UAV` barrier (not a transition) is generated when a resource transitions from `UNORDERED_ACCESS` to `UNORDERED_ACCESS` — this flushes L2 cache between dependent Compute passes.

**Important limitation:** All barriers use `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES`. Per-mip and per-slice tracking is not implemented (see tech_debt.md §1).

3. **State is persistent:** `VirtualResource::currentState` carries over between passes within the same frame. Each transition updates both the virtual record and the physical resource via `gpuResource::setState()`.

### 3.3 Execute Phase (`renderGraph::execute(d3d12CommandList*)`)

Iterates `passRecords` in submission order:

1. Injects `autoBarriers` via `ResourceBarrier()`.
2. For each `writesRtv` entry: clears the RTV if `shouldClear = true`, collects CPU handles.
3. For `writesDepth`: clears DSV to `1.0f / 0`.
4. Calls `OMSetRenderTargets` if any RTV or DSV is declared.
5. Calls `cmdList.beginEvent` (PIX marker), then `passPtr->execute(context, cmdList)`.

### 3.4 Clear Phase (`renderGraph::clear()`)

Releases all non-imported transient resources back to `renderTargetManager`. Clears `resources`, `passes`, and `passRecords` vectors. Called at the start of each frame before re-declaration.

---

## 4. rgBuilder API Reference

```cpp
// Resource creation
rgResourceHandle createTexture(name, textureDesc)           // transient texture
rgResourceHandle createBuffer(name, bufferDesc)             // transient buffer
rgResourceHandle createPersistentTexture(name, textureDesc) // cross-frame texture
rgResourceHandle importResource(name, gpuResource*, initialState)

// Resource lookup (O(N) linear scan — see tech_debt.md §5)
rgResourceHandle getTexture(name)
rgResourceHandle getBuffer(name)

// Dependency declaration (call from setup lambda only)
void read(handle)                           // SRV read in pixel shader
void writeRenderTarget(handle, clear=true)  // RTV write, optional clear
void writeDepthStencil(handle)              // DSV write + clear
void readDepthStencil(handle)               // DSV read-only bind
void writeCopyDest(handle)                  // COPY_DEST
void readCopySrc(handle)                    // COPY_SOURCE
void setPresentState(handle)                // transition to PRESENT
void readCompute(handle)                    // NON_PIXEL_SHADER_RESOURCE
void writeCompute(handle)                   // UNORDERED_ACCESS (UAV)
```

---

## 5. rgExecutionContext API Reference

Available inside execute lambdas:

```cpp
gpuResource*                getResource(handle)   // raw resource pointer
D3D12_CPU_DESCRIPTOR_HANDLE getRtv(handle)
D3D12_CPU_DESCRIPTOR_HANDLE getDsv(handle)
uint32_t                    getSrvIndex(handle)   // bindless heap index
uint32_t                    getUavIndex(handle)   // bindless heap index
```

---

## 6. Diagnostics

**`renderGraph::dumpGraph()`** emits a full barrier plan to `OutputDebugStringA`, readable in Visual Studio Output or RenderDoc. Format:

```
================ RENDER GRAPH PLAN ================
[PASS] GeometryPass
  [TRANSITION] GBuffer_Albedo: COMMON -> RENDER_TARGET
  [TRANSITION] DepthBuffer: DEPTH_WRITE -> DEPTH_WRITE  (no-op, omitted)
[PASS] LightingPass
  [TRANSITION] GBuffer_Albedo: RENDER_TARGET -> PIXEL_SHADER_RESOURCE
[PASS] TAAPass
  [TRANSITION] HDR_Output: RENDER_TARGET -> NON_PIXEL_SHADER_RESOURCE
  [UAV SYNC] TAA_History (Waiting for previous UAV writes)
...
===================================================
```

---

## 7. Known Limitations (refer to tech_debt.md for full details)

- **No topological sort or pass culling.** Passes execute in submission order regardless of whether their outputs are consumed.
- **No per-mip / per-slice state tracking.** `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES` is always used. Mipmap generation passes must manage their own barriers externally.
- **No VRAM lifetime aliasing.** All transient resources hold physical memory simultaneously throughout the frame.
- **Single Graphics Queue.** `execute()` accepts one command list. Async Compute and Copy queue scheduling is not graph-managed.
- **O(N) resource lookup.** `getTexture(name)` / `getBuffer(name)` use linear string comparison. `core::hash_combine` exists but is not yet applied here.
