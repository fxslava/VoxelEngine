# Technical Debt: Render Graph Architecture
**Date:** April 2026
**Version:** v0.10.0
**Status:** Acknowledged / Actively tracked

## Overview
The current Render Graph (`v1.1`) provides clean Setup/Execute lambda separation and reliable automatic `D3D12_RESOURCE_BARRIER` generation across all resource types (RTV, DSV, SRV, UAV, Copy). However it operates as a **Smart Linear Barrier List** — passes execute in submission order with full-resource state tracking only. Several architectural upgrades are required to scale toward an AAA-level pipeline.

---

## 1. 🔴 Critical — Subresource State Tracking (Actively Causing Pain)

**Problem:**
`compile()` always emits `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES`. The `generate_mips.hlsl` shader is already in the project and requires reading `Mip 0` (SRV state) while simultaneously writing to `Mip 1` (UAV state). This is physically impossible with the current single-state tracking per resource. The mipmap pass is currently forced to manage its barriers manually outside the graph, breaking the encapsulation invariant.

**Proposed Solution:**
- Extend `VirtualResource::currentState` from a single `D3D12_RESOURCE_STATES` to `std::vector<D3D12_RESOURCE_STATES>` indexed by mip slice.
- Add `readMip(handle, mipSlice)` / `writeMip(handle, mipSlice)` declarations to `rgBuilder`.
- Generate targeted barriers with specific `Subresource` indices instead of `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES`.

---

## 2. 🔴 Critical — Topological Sorting & Pass Culling

**Problem:**
Passes execute in the exact order submitted via `addPass`. There is no backward-traversal analysis from the final BackBuffer. A disabled TAA pass still executes and writes to its history buffer — wasting GPU cycles — because the graph cannot identify unreferenced virtual resources.

**Proposed Solution:**
- Implement backward-traversal topological sort during `compile()`, starting from the `setPresentState` resource.
- Mark passes as `culled = true` when all their write targets have no downstream readers.
- Skip `execute` lambdas for culled passes. Already exists in spirit: `TAAPass::isEnabled()` is checked manually in the renderer, not by the graph itself.

---

## 3. 🟡 High — True VRAM Aliasing via Placed Resources (Lifetime Analysis)

**Problem:**
`compile()` allocates physical VRAM for all virtual resources upfront. `renderTargetManager` acts as an object pool by name, but there is no lifetime-based overlap analysis. Peak VRAM = sum of all transient resources simultaneously, even when their usage windows don't intersect (e.g., the Depth Buffer during geometry is never alive at the same time as a postprocess UAV).

**Proposed Solution:**
- Track `firstPassIdx` and `lastPassIdx` for every `VirtualResource` during the setup phase.
- Implement a memory aliasing allocator using `D3D12 Placed Resources` on a common heap.
- Overlap physical addresses for resources whose lifespans `[firstPass, lastPass]` do not intersect, reducing peak VRAM significantly.

---

## 4. 🟡 High — Async Compute Queue Integration

**Problem:**
`renderGraph::execute()` is hardcoded to accept a single `d3d12CommandList`, restricting all work to the Graphics Queue. This becomes a bottleneck as the CUDA simulation layer matures and cross-queue synchronization (`ID3D12Fence` ↔ `CUexternalSemaphore`) needs to be expressed declaratively inside the graph rather than hardcoded in the renderer.

**Proposed Solution:**
- Add `QueueType { Graphics, Compute, Copy }` field to pass declarations.
- During `compile()`, automatically inject `ID3D12Fence` signal/wait pairs at queue boundaries.
- Expose `execute(graphicsCmd, computeCmd)` taking multiple command lists, one per queue.

---

## 5. 🟢 Medium — O(N) String Lookup in Resource Registry

**Problem:**
`getTexture(name)` and `getBuffer(name)` perform linear `std::string ==` comparisons over the `resources` vector. As pass count and resource count grow, this generates unnecessary CPU cache misses during `compile()`.

**Current State:** `core::hash_combine` utility exists in `src/core/hash.h` but is not wired into the Render Graph resource registry.

**Proposed Solution:**
- Replace `VirtualResource::name` (used for lookup) with a `uint64_t` `StringID` pre-hashed via `core::hash_combine`.
- Switch the internal registry from linear `std::vector` search to `std::unordered_map<uint64_t, uint32_t>` (StringID → resource index).
- Keep `std::string` for debug display and `dumpGraph()` only.

---

## Closed Items ✅

| Item | Closed in | Notes |
|---|---|---|
| Compute barrier support (`readCompute`/`writeCompute`) | v0.9.0 | UAV barriers and `NON_PIXEL_SHADER_RESOURCE` transitions implemented |
| TransparentPass added to HybridPipeline | v0.10.0 | Correct blend state and ordering after LightingPass |
| RenderGraph buffer support (`createBuffer`, `acquireBuffer`) | v0.10.0 | `renderTargetManager` extended for `gpuBuffer` pooling |
| `dumpGraph()` diagnostic tool | v0.10.0 | Emits transition/UAV barrier plan to `OutputDebugString` |
