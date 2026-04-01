# Technical Debt: Render Graph Architecture
**Date:** April 2026  
**Status:** Acknowledged / Postponed until rendering pipeline matures (PBR, Shadows integration).

## Overview
The current Render Graph implementation (`v1.1`) successfully abstracts `D3D12_RESOURCE_BARRIER` generation and provides a clean Setup/Execute lambda separation. However, it currently functions as a **Smart Linear Barrier List** rather than a true Directed Acyclic Graph (DAG). To scale to an AAA-level pipeline, several fundamental architectural upgrades are required.

---

## 1. Critical Priority: Topological Sorting & Pass Culling
**The Problem:**
Currently, passes are executed in the exact order they are submitted via `addPass`. The graph does not analyze the dependency chain originating from the final BackBuffer. If a pass writes to a resource that is never read by subsequent passes (e.g., an SSAO pass when SSAO is disabled in settings), the graph will still execute the pass, wasting GPU cycles.

**Proposed Solution:**
* Implement a backward-traversal topological sort during the `compile()` phase.
* Identify unreferenced virtual resources.
* Flag passes that only write to unreferenced resources as `culled = true` and skip their `Execute` lambdas during graph execution.

## 2. High Priority: True VRAM Aliasing (Lifetime Analysis)
**The Problem:**
While the `renderTargetManager` acts as a resource pool, the current graph allocates memory for *all* virtual resources upfront during `compile()`. It does not overlap memory for resources with disjoint lifespans (e.g., reusing the Depth Buffer memory for a later Post-Processing UAV). The peak VRAM footprint equals the sum of all transient resources.

**Proposed Solution:**
* Track `FirstPass` and `LastPass` indices for every virtual resource.
* Implement a memory aliasing allocator (using D3D12 Placed Resources).
* Overlap physical VRAM addresses for resources whose lifespans (`[FirstPass, LastPass]`) do not intersect.

## 3. Medium Priority: Subresource State Tracking
**The Problem:**
Automatic barriers are currently hardcoded to transition the entire resource: `b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES`. 

**Why it's a debt:**
This breaks down for advanced algorithms like **Hierarchical Z-Buffer (Hi-Z)** or **Mipmap Generation**, where a Compute Shader must read from `Mip 0` (SRV state) and write to `Mip 1` (UAV state) simultaneously.

**Proposed Solution:**
* Expand the state tracking system from a single `currentState` to an array/bitmask tracking the state of individual mips and array slices.
* Generate targeted barriers for specific subresources.

## 4. Medium Priority: Async Compute Integration
**The Problem:**
The `renderGraph::execute` method is hardcoded to receive a single `d3d12CommandList`, restricting all work to the primary Graphics Queue.

**Proposed Solution:**
* Expand pass declarations to specify the target queue: `QueueType::Graphics`, `QueueType::Compute`, or `QueueType::Copy`.
* During `compile()`, automatically inject cross-queue synchronization (`ID3D12Fence` signals and waits) when a resource moves from a Compute queue to a Graphics queue.

## 5. Low Priority: String Lookups for Resource Resolution
**The Problem:**
Methods like `getTexture(name)` and `getBuffer(name)` use linear `O(N)` string comparisons (`std::string ==`) inside loops during the compilation phase. As the number of passes and resources grows, this will cause unnecessary CPU cache misses and frame-time spikes.

**Proposed Solution:**
* Replace `std::string` names with 64-bit pre-hashed `StringID`s (using the existing `core::hash_combine` utility).
* Switch virtual resource storage from `std::vector` linear searches to `std::unordered_map` or flat arrays indexed by IDs.