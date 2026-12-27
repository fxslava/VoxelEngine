# ISOLITH 0.6.3 · Vista and CUDA residency

For local evaluation, develop combines Vista 39a2188 and CUDA ad7490e on
a941b1a. The engine sources and shaders match the tested 98f3255 tree.
The distribution adds the 0.6.3 version resource and this documentation.

## Ownership and ordering

Vista registers spatial interests and propagates the strongest applicable
priority to affected pages, ancestors and density dependencies. Admission
and regional refresh ordering share that resolution. Active sculpt
dependencies remain protected during exchange and budget enforcement.
Revision checks govern the transition between a parent and its children.
A queued request, a physical grant, a published mesh and a depth-tested
pixel can occur at different times.

CUDA accounts for density owners separately from mesh runs. It consumes
deferred feedback once and heats selected pages. A cold eligible page can
remain resident until replacement requires its space. Recheck supply and
current demand before revocation. Price mesh headroom using live vertices
at the governor target. Allow a final exact estimate when only a fraction
of an average run fits. Include hidden ancestors of camera roots when
reconciling a budget loss. Reclaim holes when scratch promotion exhausts
the contiguous tail. Material and staging resources have separate lifetimes.

## Known limitation for the next wave

During a Canyon ridge stroke, the entire viewport can fall back to L4 while
a sibling family waits for revision-consistent coverage. The combined
capture showed this at frames 117–127 with no mesh or density eviction.
The upper refresh published at tick 122 and drew at 128. Preserve the
revision guard until a complete alternative handoff is proven safe.
No change to this behavior is included in the distribution.

## Evidence

* [Vista counters and timing](vista-counter-audit.md)
* [CUDA ownership and repair](cuda-cache-ownership.md)
* [Physical measurements, cases and limits](cuda-physical-validation.md)
* [Pre-repair inventory](cuda-residency-audit.md)
* [Standalone replay boundary](../../tests/residency_replay.md)

The combined priority audit covers the shared Vista contract. The standalone
replay models the earlier scheduling interface and records DX12 hidden-child
refresh differences separately. Transfer payloads and host wait durations
do not establish device stall cycles.
