# Technical Specification: Render Graph (v1.2)
**Date:** April 2026 · **re-verified** against `develop` @ `d04448a`
**Status:** Production — Smart Linear Barrier List

> **v1.2 changes.** `readIndirect` and `setShaderResourceState` were missing from §3.2 and §4;
> `compile()`'s return value and its allocation-failure path were undocumented; the GPU timestamp
> integration in §3.3 is new; and four references to a `tech_debt.md` that does not exist now
> point at §7.

---

## 1. Overview

The Render Graph provides declarative GPU pass submission with automatic `D3D12_RESOURCE_BARRIER` generation. It decouples resource dependency declaration (Setup phase) from GPU command recording (Execute phase), and manages transient VRAM allocation through the `renderTargetManager` pool.

**What it is:** A smart linear barrier list with resource pooling.
**What it is not:** A true DAG with topological sort, pass culling, or VRAM lifetime aliasing. These are listed in §7.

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
- Dependency lists populated during setup: `reads`, `writesRtv`, `readsDepth`, `writesDepth`, `writesCopyDst`, `readsCopySrc`, `presents`, `shaderResourceOuts`, `readsCompute`, `writesCompute`, `readsIndirect`.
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

### 3.2 Compile Phase (`[[nodiscard]] bool renderGraph::compile()`)

Executed once per frame before `execute()`. **It returns `bool`, and the caller must honour it** —
`false` means this frame has no valid resource set and `execute()` must not be called:

```cpp
if (frameGraph.compile()) frameGraph.execute(&frameList);
frameGraph.clear();
```

Steps:

1. **Resource Allocation:** For each non-imported virtual resource with no physical backing, calls `renderTargetManager::acquire(textureDesc)` or `acquireBuffer(bufferDesc)`.

   **On failure it retries once**, after `rtManager->flushRetired(/*waitForGpu=*/true)` has
   reclaimed every retired transient. If the second attempt also fails, `compile()` logs the
   resource by name and returns `false` — **dropping the frame rather than recording passes
   against a resource that does not exist.** An imported resource that arrives with a null
   pointer is refused the same way.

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
| `setShaderResourceState` | `PIXEL_SHADER_RESOURCE` |
| `readCompute` | `NON_PIXEL_SHADER_RESOURCE` |
| `writeCompute` | `UNORDERED_ACCESS` |
| `readIndirect` | `INDIRECT_ARGUMENT` |

`readIndirect` is what every `ExecuteIndirect` argument buffer declares — `IndirectVoxelPass`
imports the tile args and the eleven per-cascade command buffers through it. `setShaderResourceState`
declares a resource a pass *leaves* readable rather than one it reads, which is how a pass that
writes a UAV hands it to the next pass's SRV without that pass having to re-declare it.

A `UAV` barrier (not a transition) is generated when a resource transitions from `UNORDERED_ACCESS` to `UNORDERED_ACCESS` — this flushes L2 cache between dependent Compute passes.

**Important limitation:** All barriers use `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES`. Per-mip and per-slice tracking is not implemented (§7).

3. **State is persistent:** `VirtualResource::currentState` carries over between passes within the same frame. Each transition updates both the virtual record and the physical resource via `gpuResource::setState()`.

### 3.3 Execute Phase (`renderGraph::execute(d3d12CommandList*)`)

Iterates `passRecords` in submission order:

1. Injects `autoBarriers` via `ResourceBarrier()`.
2. For each `writesRtv` entry: clears the RTV if `shouldClear = true`, collects CPU handles.
3. For each `writesDepth` entry: clears the DSV to `1.0f / 0` if `shouldClear = true`, binds it.
4. Calls `OMSetRenderTargets` if any RTV or DSV is declared.
5. Calls `cmdList.beginEvent` (PIX marker), opens a **GPU timestamp zone**, then
   `passPtr->execute(context, cmdList)`.

**GPU timing.** `setGpuProfiler(rhi::GpuTimestampProfiler*)` is optional; null (the default)
records nothing. When set, `execute()` opens one zone per pass carrying the same name the PIX
marker does, so a capture and the profiler timeline agree about what a pass is called. The zone
brackets the pass's **own commands and not its barriers** — those are issued above it and belong
to whoever caused the transition, not to the pass that has to wait for it.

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

// Resource lookup (O(N) linear scan — see §7)
rgResourceHandle getTexture(name)
rgResourceHandle getBuffer(name)

// Dependency declaration (call from setup lambda only)
void read(handle)                           // SRV read in pixel shader
void writeRenderTarget(handle, clear=true)  // RTV write, optional clear
void writeDepthStencil(handle, clear=true)  // DSV write, optional clear
void readDepthStencil(handle)               // DSV read-only bind
void writeCopyDest(handle)                  // COPY_DEST
void readCopySrc(handle)                    // COPY_SOURCE
void setPresentState(handle)                // transition to PRESENT
void setShaderResourceState(handle)         // leave readable as PIXEL_SHADER_RESOURCE
void readCompute(handle)                    // NON_PIXEL_SHADER_RESOURCE
void writeCompute(handle)                   // UNORDERED_ACCESS (UAV)
void readIndirect(handle)                   // INDIRECT_ARGUMENT (ExecuteIndirect args)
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

## 7. Known Limitations

- **No topological sort or pass culling.** Passes execute in submission order regardless of whether their outputs are consumed.
- **No per-mip / per-slice state tracking.** `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES` is always used. Mipmap generation passes must manage their own barriers externally.
- **No VRAM lifetime aliasing.** All transient resources hold physical memory simultaneously throughout the frame.
- **Single Graphics Queue.** `execute()` accepts one command list. Async Compute and Copy queue scheduling is not graph-managed.
- **O(N) resource lookup.** `getTexture(name)` / `getBuffer(name)` use linear string comparison. `core::hash_combine` exists but is not yet applied here.
