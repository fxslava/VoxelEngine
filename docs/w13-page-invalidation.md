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
