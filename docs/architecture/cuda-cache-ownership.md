# CUDA cache ownership and replay

[Physical validation](cuda-physical-validation.md) · [Baseline inventory](cuda-residency-audit.md) · [Host replay](../../tests/residency_replay.md)

## Why repair the physical cache

The shared matcher already consumes free supply first. The CUDA sink then
walked the remaining candidates regardless of allocation demand, including
never-drawn stencil pages with temperature zero. CUDA also applied a mesh
slack threshold to density retirement. Replacing the whole planner would
leave both faults downstream of the new code.

On the 540-frame Canyon route, the first free-supply retirement in the
instrumented 6.1.1 recording (df7e6d8) was L1 (60,11,70), slot 1863,
frame 121, with 3,660 slots free. All 6,189 density evictions had at least
3,314 free slots. The 1,850 mesh evictions were unpaired cold retirements.
The same route on 36c24f7 had 4,402 grants, zero density evictions, 518
mesh evictions and 345 mesh reloads. The original had 8,449 grants, 4,047
density reloads and 1,280 mesh reloads. Measured density uploads fell from
4,144 to 2,183. Mesh and staging counts depend on estimate completion.
These are event counts from specific runs, not a frame-time prediction.
The default camera converged on both revisions. This route demonstrates a
travel and retention defect, not universal stationary instability.

## Physical rules

* The density pool is shared across levels. Grant, readable table entry,
  current payload, selected geometry and material ticket are separate states.
  A candidate has no side effects until a compatible allocation needs it.
  The ledger rechecks free space, visibility, parent presence, leaf status
  and owner vetoes when applying an exchange. An earlier hit or refusal can
  leave space that the zipped plan thought was taken.
* The shared mesh planner still receives logical supply. Estimate it from live
  vertices and the same 85% ceiling as the governor. Promotion can compact a
  fragmented tail. After estimation, recheck current demand and actual live
  cost before committing a proposed victim. Only a successful nonempty
  publication can spend that proposal. The existing governor handles residual
  overshoot. Only compact when a promotion cannot fit in the contiguous tail.
* Warm off-camera runs remain resident and reclaimable. The adaptive controller
  prices represented pages of the last camera partition, including only its
  empty measurements. Density admission still expands and deduplicates the
  actual sampled owners and ancestors separately. The optional split estimate
  is not an exact forecast of halo costs.
* PageID requests do not stamp heat. Draw selection does. Coalesce delayed
  observations during an outstanding estimate, consume them once during
  refinement and discard them on a camera cut, disable or world reset.
  No new GPU waits or readback scheduling are required.
* Material events have independent surface, solid and decoded namespaces.
  A pinned refusal does not free a ticket. Reset and LRU replacement have
  distinct events. Signed material levels never enter geometry ancestry.

The Wave 6.2 branch owns Vista resolution, interest inheritance, ordering,
active protection and revision handoff. No new priority contract is required.
Keep its queue chronology and protection metadata when combining branches.
The standalone host oracle models 6.1.1. Use 6.2's priority audit and
production ledger fixtures for the combined revision.

## Reproduce

From a leased worktree build Release with CUDA enabled in out/dual and
disabled in out/native. Stage portable copies with tools/package_wave6.ps1.
Use the identical unedited 0.6.1.1 Canyon scene and terrain sidecar in both.
Run every editor under isolith_slot.ps1 benchmark with the lease session.
Use a fresh writable capture folder and isolated APPDATA and LOCALAPPDATA.
Set ISOLITH_ADAPTIVE=1, ISOLITH_PAGE_TRACE to an absolute events.csv path,
and optionally ISOLITH_DECISIONS=1 for the large replay and table census.
Set ISOLITH_TRACE_INPUT=1 for sculpt evidence.

~~~text
EditorApp.exe --backend cuda --no-splash --scene assets/scenes/Canyon.scene --headless-size 960 540 --headless-camera 0 544 -28 --headless-pitch 0.55 --headless-pivot 30 --capture-dir <run> --exit-after-frame 1250
~~~

Repeat with dx12. Use 540 frames and append --terrain-script with the absolute
path to tools/canyon_residency.json for travel. The route makes small steps,
returns twice, then crosses the cut threshold and returns twice. For moving
sculpt use 315 frames and --exercise-clay 0 10 --exercise-stroke moving
--sculpt-travel --sculpt-start 55 without a terrain script. The script owns
input while active. Run pressure tests in disposable copies. Set the scene's
meshCacheBudgetMB to 512 for the stationary mesh test. Separately set
voxelMemory.densityArenaSlots to 16 in engineConfig.json for the route with
the 4,096-page reserve. The host density-only fixture isolates density
shortfall without mesh pressure.

~~~text
python -B tools/check_cuda_residency.py <still>/events.csv --frames 1250 --stationary
python -B tools/check_cuda_residency.py <route>/events.csv --frames 540
python -B tools/residency_timeline.py comparison.html <before> <after> <dx12>
~~~

The checker expects a complete instrumented CUDA recording from cold start.
It reconciles grants, owner IDs, sampled slots and temperature. In a decision
capture cascadeLoad records physical mappings and nonphysical states per
level. tableMismatch compares resident host table entries with ledger slots.
This does not independently read back the device table. The last 1,000 frames
must retain a nonempty identical virtual draw set, consume feedback and have
no holes or geometry work. The timeline counts requested keys before final
visibility. Matching consumer revisions are a proxy for repeated fills, not
a byte-for-byte comparison. A zero-cost sentinel or deferred grant need not
have a physical mapping. DX12 adds reserve coupled handles before staging.
Compare turnover within each backend.
