# DX12 spline editing investigation

The two Windows dumps from the December 27 evaluation of `ffd038c` have different causes. The editor and symbols were matched before analysis.

## Camera collision abort at 21:01

Process 21792 stopped in Jolt's `QuadTree::AllocateNode` with “Out of nodes!” while the collision bridge installed page L1 (37, 6, 28). The terrain camera keeps publishing and evicting static meshes when the dynamic probe is idle. No physics steps ran to reclaim obsolete broadphase nodes. The last complete contact log showed 7,419 meshes and zero contact steps. This can affect both backends.

A camera-only publication test reproduced the abort before the change. The physics world now optimizes its broadphase every 64 successful terrain insertions, including pooled bodies, without advancing simulation. The count survives scene changes. The test checks current and evicted pages. It passed 20 repeated runs totaling 327,680 publications, plus a separate run with the editor's 1,024-body budget and 512 resident pages.

## GPU hang and shutdown crash at 20:42

Process 27852 reported `DXGI_ERROR_DEVICE_HUNG` (0x887A0006) after a display driver timeout. Windows recorded a LiveKernelEvent 141. During exception unwinding, the material pass dereferenced a failed timestamp map at address 8. Removal can mark fences complete without valid GPU results. The editor now skips that work during device loss and checks failed mappings. Deliberate removal of the editor's own device at frame 64 produced a logged 0x887A0005 and controlled exit 1. This tests cleanup only.

**The original GPU hang remains unresolved.** The dump supplied no useful DRED breadcrumbs or fault address. The protected kernel dump was unavailable. No natural device removal occurred during this investigation.

## Collision sampling during edits

The original application log also contained ten terrain sampler allocation warnings. Call-level diagnostics reproduced 14 failures at `CreateCommandQueue` (0x8007000E) over a 560-edit run and a gizmo replay. Previously, a new sampled scene revision could allocate a new private compute queue. The editor now shares one lazily created sampler queue per world. Each revision retains its own command recording, fence, upload and readback. Both 560-edit runs after the change, one with GPU validation and one with DRED alone, created one queue each and finished with zero failed or pending collision pages. This allocation failure has not been linked to the driver timeout.

## DX12 stress checks

GPU validation intermittently reported #942 state mismatches on the graphics list during the edit replay, including the UI target, G-buffer and temporal history. The same test also completed cleanly. Three static Mountain runs and three static Gallery runs were clean. We found no evidence identifying a faulty spline descriptor, upload or collision sampler in the original timeout.

Each editor frame slot now owns a named graphics list and allocator behind its back-buffer fence. Reset, close, signal and wait results are checked. Queue signals are ordered and concurrent waiters no longer share one event. Both spline kernels reject invalid segment indices and non-advancing tree jumps. These changes keep pipelining enabled. Five repeat runs after separating lists and five more with the fence checks completed all 300 frames with nested collision, 140 edits each and no #942 reports. These ten runs preceded the sampler change above. The native gizmo replay also passed all 21 trials under GPU validation. There is no established link between the validation reports and the user's GPU hang.

## Capture another incident

1. Run **DiagnoseSplineGallery.cmd** in either extracted folder. It forces native DX12 and requests DRED before device creation. Normal launches also retain errors in **logs/dx12-errors.log**.
2. If a failure occurs, preserve **logs/** before the next test. **dx12-session.log** and its rotated files include timestamp, process and thread, command list, density batch size, staging and sweep bytes and maximum spline node count. **engine.log** resets on launch. Include the last action, scene and any matching Windows crash dump in local evidence.
3. For deeper checks on a machine with Windows Graphics Tools, pass `--debug-layer` or `--gpu-validation` to the diagnostic launcher. GPU validation can substantially increase startup and frame times. Run **ReplaySplineEdits.cmd --gpu-validation** in the DX12 edition to repeat the script with collision enabled.

The edit job changes a tunnel point across page boundaries, collapses and reopens spans, toggles closure, changes tangents and radii, varies aqueduct dimensions and roll, scales its custom opening and exercises immediate Undo and Redo. **ReplaySplineGizmos.cmd** tests the separate viewport input path. Neither replay modifies the saved gallery.
