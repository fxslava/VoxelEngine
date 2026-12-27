# Hybrid modeling and density composition

## What broke

A standalone procedural expression starts empty. Folding a leading difference against that identity erases the cutter. The old terrain paths could also write frozen, journal or brush bytes after the expression, covering its result. A constant-solid terrain classification could then omit a cavity. A separate DX12 Mountain import shortcut and repeated cold-page retries made frozen-scene testing unreliable.

The editor loads a saved Mountain as a scene. Explicit import stays separate. DX12 gives the pending page and its halo a chance to resolve before advancing a cold working set. Startup measures elapsed time. The Vista priority policy and existing storage formats remain in place.

## Contract

The renderer and private authoring samplers start from enabled imported and frozen sources, then apply ordered editable terrain, masked bakes and persisted sculpt contributions. Only then does the compiler evaluate the active procedural stack. A seeded compile retains the existing scalar as the left operand, including on pages containing only cutters. Standalone expression compilation still has its original empty identity.

For pitch p, a nonzero density byte b maps to signed distance (127 − b) × 2p / 127. Empty air supplies the far positive identity. Negative distance denotes material. Union uses min(a,b), difference max(a,−b) and intersection max(a,b). Smooth union and smooth difference use the existing polynomial kernel. Convert back with round and clamp to [0,255] at the output boundary. A byte is a continuous field sample at the available precision. The sign test belongs to surface extraction. An unmodified input must round-trip exactly.

The compiler processes ordered roots and nested expressions. A missing cutter in a page is a no-op. A global intersection outside its operand writes air. Moving a local shape invalidates both footprints. Changes to the presence or order of global masks also invalidate their global effect. Dirty regions propagate through L0–L10. Base occupancy alone cannot determine the final surface. Render and authoring samplers use the same coordinate convention and separate resources.

## Sparse baking

ProceduralBake snapshots the expression and selects complete roots in scene order. A wrapped shape includes its wrapper. Group selection expands to the corresponding ordered roots. A nested operand cannot silently leave its binary expression. Moving a selected operation ahead of an omitted predecessor is rejected if the expanded fine page boxes overlap. This conservative test may reject disjoint shapes in the same page. Root-level intersections and dependencies on global masks are excluded from regional baking.

A private worker evaluates the base and selected result at matching lattice sites per cascade. It visits the union of the regional page boxes, stores only changed bytes with the existing masked-page operation and skips identical pages. The comparison uses three 32³-byte buffers plus backend scratch, journal and bounded page caches. It does not populate the viewport cache. The scene thread waits for the worker and serializes editing and file snapshots during this interval.

Generation checks and the journal transaction guard publication. A paired undo command swaps source entities and the exact layer transaction. Consumed transform groups retire with the source. Hidden or unselected siblings retain their group. Conflicting later terrain edits must be undone first. Save As persists layer settings and journal data in the existing scene snapshot. The legacy --voxelize-layer deployment exercise still targets the older frozen export path. Use the editor bake command or the modeling replay for hybrid density.

## Hierarchy and interaction

Each node has one transform owner. Groups carry local transforms and do not reorder the Boolean stack. Root order comes from layer order and stable identity. World matrices compose parent first. The inverse affine map evaluates the local shape. The reciprocal square root of the maximum absolute row sum of inverse × inverse-transpose scales the distance. This gives minimum axis stretch for orthogonal axes and a conservative field under shear. It preserves the zero set. Binary operators retain their uniform scale rule. Reparenting refuses cycles, occupied slots and local shear that cannot be represented as translation, rotation and scale.

Cones and frusta use a capped axial profile with independent end radii, including a zero tip. Torus adds a ring profile. Existing capsule, rounded box and scaled sphere cover rounded passages and ellipsoids. All use the same transformed bounds, selection and serialization paths. The viewport samples the current surface on a private ray query. A visible hit selects the matching live primitive. Explicit overlap cycling can reach obscured candidates. Frozen or baked surfaces have no editable procedural source.

Voxel Layers separates frozen sources from the editable journal. Order is local to the section. RAM and payload figures exclude GPU allocations, historical journal records and metadata. Refresh updates the counters. Layer controls and sculpt targeting do not convert the underlying storage representation.

## Evidence and limits

The independent byte oracle in tests/support/hybrid_reference.h uses analytic sphere and cylinder distances across two neighbouring pages in four types of input. Six stages cover the base, sphere, overlap, motion, tunnel alone and restoration. DX12 checks private samples and render buffers including a seam. CUDA checks the device density result. Profile probes cover rotated and inverted shapes. Host tests separately check cascade coverage, eviction and reconstruction, hierarchy, shortcuts and serialization.

The original Mountain gate used a frozen voxel file. The gallery also runs on the imported heightfield with its existing material recipe. The capture comparison distinguishes the two sources. Each cross-open uses a new process and the other backend. The scripted picking check calls the editor query at viewport centre. GUI gestures and focus behavior still merit hands-on review. An early DX12 gate attempt reported a sampler fence failure and device removal 0x887a0006. Debug-layer and ordinary reruns succeeded. The cause of that individual failure remains unconfirmed.

## 0.7.1 contact integration

F6 and the nested headless route share the terrain contact runtime. It maintains its own CSG change history, independent of the renderer clearing its dirty rectangles. A changed node invalidates retained page bounds that overlap the union of the old and new influence regions, expanded for sample support. A change to global mask membership or order refreshes the whole requested set. The publication token represents both the local expression change and the eight-owner journal revision. Replaced jobs must drain before new work installs. Until then the capsule guards traversal.

A contact worker reads the final composed 32³ pages into a 33³ XZY lattice including positive faces, edges and the corner. An optional topology probe uses the same captured expression for its child. The private samplers reuse the bake evaluation path. Device readbacks stay on workers. The existing journal path handles pages outside procedural influence, including regions vacated by a move or a bake. Collision meshing, Jolt installation limits, nested 5/10/20/40 m refinement and Vista scheduling retain their existing owners.

To reproduce, generate the scripts with python -B tools/contact_modeling.py <directory>. Run MountainVirtual with ISOLITH_CONTACT=nested and ISOLITH_CONTACT_SWEEP=0,0,140 at the default speed. Start the camera at (92,162,−350) with pitch 0. Pass contact.json as the terrain script, save the scene and allow 920 frames. The camera stops at the sphere near z = −335.34. Translating its group opens the route. The camera enters the live tunnel before frame 480 and reaches z = −210 after baking. Reopen the save on the other backend with cold.json and a 12,0,0 sweep from (92,162,−255) for 220 frames. The baked wall should block the capsule near x = 97.12. Confirm the same material recipe, five density probes and zero failed pages.
