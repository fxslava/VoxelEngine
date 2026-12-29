# Volumetric masks engineering handoff

Continue on `feature/volumetric-masks`. Wave 11.1 evaluation closed at `78a23915664f88546ea45ee6144ace01acc20ae3`. Its engine matches the measured revision `8549942`. All eight worker contributions are included. No separate Wave 11.2 changes, stashes or in-progress worker edits were found at closeout. No Wave 11.2 scope has been agreed.

## Completed

Wave 11 added sparse editable fields, seven runtime formats, painting, persistence, vegetation and tint invalidation and a manually painted Mountain study. Wave 11.1 added camera-relative section placement, stationary X/Y/Z cuts, captured axis dragging, terrain clipping with density-derived caps, Vista and PageID filtering and full spherical section strokes. The original scenes are unchanged.

Prior Intel UHD 630 DX12 Release results include 498 passing native tests, mesh and editor input checks, zero invalid IDs during both recorded sweeps and exact reload of all 1,951 authored pages. See [qualification](w111-qualification.md), [controls and reproduction](w111-sections.md) and [streaming](w111-section-streaming.md). Closeout added no tests.

## Outstanding

- Manual acceptance remains open. Check frontal and near-parallel handle feel, camera crossings, cave rims and distant LOD transitions. Prior input replay used editor events.
- Profile slower cave views and transient replacements on partition changes. With grass off, moving sections measured 40.27 ms median GPU on Mountain and 69.43 ms on MountainCaves. Cave P95 reached 114.52 ms. Parent coverage returned immediately, with full detail settling over several frames.
- Agree the next scope before starting Wave 11.2. Procedural geology remains deferred. No release, develop integration or push is approved.

## Resume

The durable local archive is `C:\ISOLITH\Handoffs\volumetric-masks-w11-01a2c153`. Start with `HANDOFF.md`. It includes the source refs, reports, both galleries, private runtime, launchers, original map and save generations. Keep the saved scenes with their layers and sidecars. Paths in historical receipts describe the original S06 runs.

Use the current registered workspace workflow with a fresh lease based on the feature tip. The old S06 session is retired. The checkout helper creates a new branch, so use a unique session branch from the verified tip and preserve the existing feature ref. Re-resolve the asset map in a fresh build directory. The old CMake cache contains absolute paths and references read-only S03 dependency sources. Check pins and source availability first. Do not write to the archive as a development checkout.
