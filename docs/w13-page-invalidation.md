# Wave 13 paint propagation

The editable field library assigns a monotonic revision to each committed page.
A read for encoding checks that revision under the library mutex. Publication
also checks the selected key, target revision and tile state. Reusing an old
key after erase, undo or scene replacement cannot accept the retired job.

For a diagnostic field the renderer admits visible edits before cold pages,
including the sampling support of section cuts. Up to 256 explicit tiles
share one upload batch per frame. An urgent edit can bypass a pending cold
batch, and constants need no texture upload. Compatible atlas growth preserves
slot addresses by copying the old texture on the direct queue. Frame fences
retain both resources. Unpublished tiles use the field fallback.

The GPU terrain planner previously discarded the entire working set on a
local mask change. The packed source now compares changed cells and forwards
their sampling support. The planner tests occupied pages at every level,
including shading taps and the material generator's neighborhood. A stale
physical slot stays private until rebaked. Sampling falls back through clean
ancestors. The refresh queue survives across frames without another feedback
request. Eviction takes precedence over refreshing a recycled address.
Generation, detail repair and publication run in order on the direct queue
with frame-owned uploads. Delayed feedback contains requests, never texels.
An edit larger than the normal work budget can take several frames to settle.

Grass correction hash probes now read the full byte offset. Testing its low
byte lost colliding tiles for 256-byte aligned payloads. Compare the previous
and current admitted page sets for both correction roles. Refresh density or
tint over the union of incoming, changed and retired footprints, including
filter support. This covers camera motion and eviction even without a stroke.

Run `tools/test_w12_source.ps1` with the granite Mountain archive for CPU
coverage. Under the workstation adapter lease run `tools/w13_pages.py` from
integration with a private output directory. Compare active, invalidated and
refreshed counts during frames 133–154 and the captures for overlapping
mask dabs, erase, undo, redo and limited-residency BC7 color painting.

## Sampling support for brush edits

The previous 48 tiled metre halo assumed the stock generator. Enlarging
a shared rock preset could move a palette anchor outside it. A smaller
stencil could also miss AO samples when a material scales its radius.

The source of truth for a stroke is the union of actual writes along its
path. This includes intermediate dabs, erase and the before/after pages of
an undo. For the four standard masks each changed quantized cell contributes
its center plus or minus one field pitch, the support of trilinear filtering.
Custom masks use field change events padded by the field pitch. These are
independent of material resolution. Each frame carries up to 64 boxes,
merging the overflow into the last box. This can include untouched space
between distant edits but never drops a changed sample.

Both geological implementations evaluate height at the sample position
and select the palette at the winning site's anchor. The fine site in the
containing cell scores at most `3 (0.5 + 0.12 jitter)^2`. P14b adds zero
border penalty to that site. P7a also includes it. Since no candidate gains
more than `6 clusters`, adding this bonus and taking the square root bounds
the winning site's displacement before warp. Add the maximum per-axis warp
and convert to world units with rock scale and tiling. The analogous gravel
bound uses the nearest containing cell, the warp vector length and the
coarsest frequency. See `GeologySupport::anchorReach`. Blends are normalized
so independent maxima over contributing assets and the fallback suffice.
A change also includes the previous revision's maxima for that frame.

For each resident page at each LOD, let h be the spacing between samples.
The inclusive bounds run from grid origin plus signed page index times 4h
to that position plus 3h. The normal stencil reaches h. AO can extend this
to 2h or 4h when its scaled radius allows. Diagonal taps never extend farther
per axis. Heights have no dependency on neighboring palette decisions, so
the conservative padding is the larger of anchor and detail reach plus h
for the lighting interpolation. CPU and shader share this calculation in
`geoSupport.hlsli`. A small relative allowance covers floating point error
at exact boundaries. A direct shading overlap takes priority over a halo hit
even when several regions overlap the same physical slot.

Geometry-only sculpting does not change the world-space material function.
Newly exposed surfaces request missing samples through visibility feedback.
A simultaneous mask write still marks affected resident samples directly.

Build `tools/test_w13_support.cpp` with C++17, `src/core/fields.cpp` and
the `src` include directory. It exercises negative coordinates, faces,
edges, corners, all thirteen supported levels, AO thresholds, enlarged
presets, restoration, painting, erasure and the bounded region list.
