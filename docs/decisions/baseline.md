# Implementation baseline and review findings

The navigation set was traced against local `develop` at `bf6b9680a7a6a49009f961d436634eb19813f417`. Compare the target branch with that revision before applying any implementation claim to a different checkout.

| Evidence | Reading rule |
| --- | --- |
| Enforced | The linked source rejects, orders, transforms or checks the condition. Exercise the enforcement when changing it. |
| Observed | A path or behavior found in source at the baseline. Configuration, backend and future source revisions can differ. |
| Design intention | A proposal or desired contract recorded by the [roadmap](../../ARCHITECTURE_ROADMAP.md) or a report. Look for corresponding enforcement before relying on it. |
| Recommendation | A proposed verification step. Execution evidence, when available, belongs with the result. |
| Unverified | Requires a source trace, data sample, measurement or decision before it can guide implementation. |

## Unmerged branches

Local refs at discovery. Use `git log develop..<ref>` and `git diff develop...<ref> -- <area>` before applying a branch report to current code.

| Ref | Audited tip and relevance |
| --- | --- |
| `feature/wave19-vehicle-runtime` | `f7817406a933ed979e13ff0dd4fdf76e8bc86b31`, eight commits ahead. Jolt AWD buggy, fixed-step play/runtime poses, body-driven collision demand, driver cameras and replay are branch-local. Inspect branch copies of the paths and tests listed in [physics](../systems/physics.md). |
| `feature/mountain-tech-demo` | `f2c0c7451f42587d8ccb014da0edcad1919fd0bd`, eight commits ahead. Demo scene integration, bunker and scene/material changes, private authoring and portable manifest. Consult for demo reproduction. |
| `maintenance/workspace-storage` | `75e4b42f577de570f674ce16349200fc7a2170bf`. Source for managed workspace workflow. Follow the active external workspace skill when the checked-out instructions predate it. |
| `feature/repository-workflow` | `2717a1cfbed994a994d257c93931c499e4b5e8d4`. Divergent local workflow branch containing the finish-wave skill. Its workflow metadata is not evidence for runtime behavior. |

Held experimental stage, substrate, coverage and vegetation branches may contain different inputs or intended defaults. Resolve ancestry and compare the touched implementation before carrying forward a result. An active lease establishes workspace ownership.

## Historical material and contradictions

- The [older architecture overview](../architecture/00-overview.md) gives `EditorApp` as the CUDA-oriented editor entry. The current [native build](../../cmake/NativeDX12.cmake) uses `EditorApp` for the backend launcher and builds `EditorDx12` separately. [CUDA build](../../src/editor/CMakeLists.txt).
- The [Wave 2 support table](../dx12-compute-wave2.md) describes the earlier heightmap route. Current native density stages journal-backed height layers. [`Density::stage`](../../src/dxcompute/density.cpp).
- The [hosted CI job](../../.github/workflows/ci.yml) summarizes detected GPU skips. A zero skip count alone does not establish GPU execution on the intended adapter. Root CUDA language enablement is conditional in the current [build](../../CMakeLists.txt).
- The [cinematic setup guide](../demo-setup.md) and [packaging script](../../tools/package_cinematic.ps1) describe different default input resolution. Use the script's verified map and record the resolved inputs for reproduction.
- The [earlier field guide](../w17-fields.md) describes VVF2 for hybrid fields. The current [field archive writer](../../src/core/fields.cpp) also uses VVF3 when sharing a band grid. [Fields and vegetation](../systems/fields-vegetation.md).

## Open questions and potential defects

- **Unverified.** Confirm backend equivalence for terrain/grass placement convergence after rapid edit/undo under simultaneous residency pressure. The systems have separate publication boundaries; the documentation audit did not run a matched device test. [Edit contracts](../contracts/edits-persistence.md).
- **Unverified.** Identify additional mutation routes that can run during asynchronous scene save. The field library handle shares an implementation, and normal field-panel gestures respect the file-busy gate. Audit the gate when adding another entry point. [Editor authoring](../systems/editor-authoring.md).
- **Potential defect, source-based.** Supplying out-of-range signed coordinates to `makePageKey` silently masks bits. Current callers have their own bounds or input domains; any new path that takes unbounded external coordinates should verify the domain before packing. No failing current caller was reproduced. [Spatial contract](../contracts/spatial-pages.md).
- **Potential defect, source-based.** `renderGraph::compile` logs that it is dropping a frame on transient allocation or missing import errors. `EditorRenderer::renderScene` throws on that failure, so the ordinary editor frame path does not recover locally. No allocation failure was injected. [Render graph](../../src/renderer/graph/renderGraph.cpp), [editor renderer](../../src/editor/editorRenderer.cpp).
