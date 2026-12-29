# CPU material hierarchy experiments

These policies run in [MaterialFrontier](../../../src/material/frontier.h), [pyramid.inl](../../../src/material/pyramid.inl) and [Atlas](../../../src/material/atlas.h). They use the same retired, validated PageID feedback supplied by [MaterialPass](../../../src/material/materialPass.h). The scheduler sees the current camera and earlier measured demand. It performs no camera prediction. The [GPU planner](../feedback/architecture.md) consumes current-frame demand and has its own policy numbers.

## Selection

Use `ISOLITH_GEO_GPU=0` with the material policy enabled. `ISOLITH_GEO_SCHEDULER` selects the CPU policy for geology at editor startup. Run a fresh cache when changing modes. The proof for modes 1 and 2 assumes an initially empty or dependency-closed cache.

| Mode | Work offered first | Remaining admission order |
| --- | --- | --- |
| 0 Control | Direct PageIDs plus required root footprints, optional Vista bootstrap and recalled roots. | Coarsest LOD first, then guaranteed coverage, squared distance and signed key. The control does not generate every intermediate level. |
| 1 Proximity | Ready guaranteed roots and up to `B − floor(B/2)` missing root jobs. | Visit complete visible pyramids in priority order, then any remaining guaranteed roots. |
| 2 Hybrid | Ready guaranteed roots and up to `B − floor(B/4)` missing root jobs. | Set a target one quarter of the unused grant above the current count. Visit support two levels coarser than direct demand toward that target, then use the proximity order. |

`B` is the effective page grant, bounded by the geology batch and set to zero when decode is disabled. A quota limits the initial coverage pass. Later work can still generate additional required roots. In hybrid mode a single dependency prefix may overshoot the intermediate target within the total grant. Demand already within two levels of the root skips that intermediate pass. A grant of one can fund just one missing ancestor. No policy needs a global synchronization point between levels.

The frontier ignores unsupported logical levels outside `−4..3+refinement`. A reusable hash table with full signed key comparison merges duplicates. Each direct brick contributes the squared distance from the camera to its center. Root footprints inherit the minimum contributing distance. Bootstrap and recalled roots can also participate. The key order for ties is logical LOD, Z, Y, X. It is independent of the order in which feedback arrived.

## Aging and support

In the hierarchy experiments, a current direct miss is overdue after 16 feedback frames from its recorded first miss. Overdue demand precedes ordinary demand. Older birth wins among overdue requests, followed by distance and key. When overdue demand exists, the initial root pass is skipped and the hybrid pass stops at the overdue head. This avoids permanently pinning other ready roots ahead of an old missing request in a constrained pool. Queue capacity and the availability of valid continuous feedback bound this mechanism. There is no service deadline if the closure itself cannot fit.

An interrupted or changed view, invalid feedback frame, disabled decode or non-geological source clears the deferred queue. With retention enabled, absent misses can survive gaps strictly shorter than 16 feedback frames. A reappearing request recovers its first miss. Current misses receive queue space before absent work, up to the physical slot capacity. Retained work can consume only unused grants and genuinely empty slots. It cannot initiate eviction. Deferred entries retain keys and age information, never payloads or ownership.

The control directly projects a child to root coverage using `coverTaps`. For a ratio `r` and signed axis `x`, this uses the inclusive bounds `floor(x/r)` and `floor((4x + 4 + r − 1)/(4r))`. The experimental modes additionally recurse through every immediate level. With `r = 2` those bounds are `floor(x/2)` and `ceil(x/2)`, including at negative odd coordinates. Taking their Cartesian product captures all cross-face, edge and corner dependencies. Repeating the operation can require additional roots beyond the control's direct projection.

Each admission recursively visits the full parent support, using stable entry indices while the hash table grows. The frontier marks each distinct key once per plan. The first, highest-priority admission that reaches shared support pays its cost. Later requests reuse that work. Within an admission the newly visited keys are ordered coarsest first. A parent is therefore either already funded by an earlier admission or earlier in this one. Hits consume a position in the physical capacity prefix and pin the slot. Only missing keys consume grant. Entries past the capacity prefix are unfunded. A short grant can leave a valid coarse prefix ready for the next update.

## Slot reuse and publication

The control partitions current work by capacity before pinning hits. Under pressure it protects the first complete intermediate footprint it finds above each eligible miss. It examines an LRU window of unpinned victims, preferring dirty and cold owners. A complete intermediate chain is optional in this mode.

Modes 1 and 2 inspect every unpinned ready or dirty owner on pressure. An unpublished reservation is unavailable. The victim order is finest logical LOD first, then dirty, cold and recent classes, then oldest visibility and signed key. The cold threshold uses a 24-epoch window. A funded child has all its required resident ancestors pinned. Any unpinned child precedes its unpinned parent in the victim order. Thus an eviction prefix cannot remove the parent of a surviving ready child. This is a different ordering from the GPU's age bands.

Atlas reserves slots in the selected order. A dirty page can refresh in place. If reservation fails, selection ends at that prefix. Slot generations invalidate stale tickets and reserved pages remain unavailable until publication. The renderer submits mixed-LOD geological jobs in one logical batch. Payload generation does not read other selected pages. The atlas then validates the tickets and the renderer applies the indirection update and neighborhood repairs in queue order. A rejected stale publication raises an error. This design assumes ordered completion of the submitted GPU work.

Invalidation of a ready parent also withdraws dependent children in the hierarchy modes. For each axis of a parent `p`, possible immediate children lie at `2p − 1`, `2p` and `2p + 1`. Traversing the resulting 27 combinations and repeating for newly withdrawn children reaches every affected ready descendant. A changed material mapping resets the cache and request history.

## Reading the checks

The optional post-publication `measureChains` walk memoizes ancestors by current physical slot. `readyChains` counts unique direct keys whose entire trilinear support to the root is resident. `completeChains` counts those chains containing at least one slot published by this batch, including a refreshed dependency. A shared publication can complete multiple chains. These counts describe the supplied PageID set. Pixel coverage, visibility in the next frame and the number of generated pages are separate quantities.

[priority_residency.cpp](../../../tests/priority_residency.cpp) covers duplicate signed keys, shared corners, one-page prefixes, invalidation and recovery, shuffled input, movement, eviction, oversubscription, overdue requests, mixed LODs, slot uniqueness and the control path. It also exercises 180,000 requests and a 65,536-page CPU admission limit. That last case checks host counters and planning capacity independently of the GPU stream's dispatch cap. The test validates reservation and publication logic in memory. Rendering and actual residency measurements require the integrated editor.
