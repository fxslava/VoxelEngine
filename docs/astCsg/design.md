# AST CSG — Technical Design Document

**Status:** **revision 2**, largely implemented. The two tables below say what has landed;
the second one is the compiler-and-downward half, which **is** on `develop` and runs every frame.

> **Corrected at the `d04448a` audit.** This line previously read "everything from the compiler
> (§3) onward is still design only", which contradicted the very table under it. The compiler,
> the ISA, the interpreter and the evaluator all landed with revision 2 —
> `compileCsgProgram`, `csgContracts.h`, `csg_eval.cu` and `CsgEvaluator` are on the frame path.

| Landed | Where |
|---|---|
| The bounds algebra, the composed 3×4 affine, the primitive support functions, the host reach mirror (§2, §9.2–9.3) | [csgBounds.h](../../src/compute/svo/csgBounds.h) / `.cpp` |
| The tree service: parentage, pre/post-order, the transform cascade, bounds passes, dirty rects, cycle and depth safety (§1.3–1.4, §9.4–9.5) | [csgTree.h](../../src/compute/svo/csgTree.h) / `.cpp` |
| `VoxelNodeComponent`, `VoxelOperatorComponent`, `VoxelPrimitiveComponent`, `VoxelLayerComponent`, Box/Cylinder/Capsule (§1.1, §11.1) | [sceneComponents.h](../../src/scene/sceneComponents.h) |
| Serialisation of all of the above, slots as UUID strings (§1.6) | [sceneSerializer.cpp](../../src/scene/sceneSerializer.cpp) |
| Outliner tree view, slot rows, canvas-as-entity, uniform-scale constraint, `ReparentCsgNodeCommand`, the Freeze stub (§1.5, §9.6, §11.2–11.3) | [sceneHierarchy.cpp](../../src/editor/panels/sceneHierarchy.cpp) |
| R1, R3, R6, R8, R12 property and regression tests | `tests/suites/test_csg_bounds.cpp`, `test_csg_tree.cpp` |

| The per-chunk compiler: prune, the §3.3 lattice, postfix emission, Ershov depth, dedupe hash (§3) | [csgCompiler.h](../../src/compute/svo/csgCompiler.h) / `.cpp` |
| The ISA and program layout, static_asserted on both sides (§4.1–4.2) | [csgContracts.h](../../src/compute/svo/csgContracts.h) |
| Exact SDFs for box, cylinder, capsule; rock's noise extracted for sharing | [density_csg.cuh](../../src/kernels/density_csg.cuh), [rock_sdf.cuh](../../src/kernels/rock_sdf.cuh) |
| The interpreter: shared-memory program, float stack, accumulator fast path, one `densityQuantise` at the root (§4.3–4.5) | [csg_eval.cu](../../src/kernels/csg_eval.cu) |
| Compile → dedupe → one launch per distinct program (§3.6, §5.1) | [csgEvaluator.h](../../src/compute/svo/csgEvaluator.h) / `.cpp` |
| Migration of legacy flat scenes on load (§1.6) | [sceneSerializer.cpp](../../src/scene/sceneSerializer.cpp) |

**Not implemented:** `CSG_OP_PUSH_LAYER` (§11.5) — the opcode is reserved
(`csgContracts.h:19`) but nothing emits it and nothing interprets it.

**Landed since this was written (`d04448a` audit):**

* **The Freeze pipeline (§10)** shipped as the *voxelize* path: `OfflineVoxelizer` +
  `VoxelizeTask` on a worker thread, driven from the outliner's "Voxelize Procedural Layer", and
  the resulting entity carries `core::VoxelLayerSource::Frozen`. See
  [`docs/architecture/02-generation-and-codec.md`](../architecture/02-generation-and-codec.md).
* **`CSG_OP_PUSH_CANVAS` is real.** The compiler emits it (`csgCompiler.cpp:197`) and the
  interpreter evaluates it (`csg_eval.cu:173`, `:203`). It is unreachable in practice for a
  different reason: `TerrainCanvas` is disabled engine-wide, because a heightfield has no
  CPU-side bound and a world holding one cannot be culled against its AST exactly.
* **`compileCsgPageProgram`** — the query-box subdivision that halves an overflowing box until
  every piece fits, rather than reporting it as empty. This is load-bearing and post-dates §3:
  a coarse cascade's box is `2^lod` times wider than a chunk's and overflows first, and reading
  overflow as "base-only" deleted the far field of every dense scene. See `csgCompiler.h:53-79`.

**Knowing departures from this document, recorded in the code:**

1. ~~**`CSG_OP_PUSH_BASE` instead of `CSG_OP_PUSH_CANVAS`.**~~ — **retired.** The opcode is now
   `CSG_OP_PUSH_BASE_RETIRED` (`csgContracts.h:11`), kept only so the numbering does not shift.
   The base-of-the-expression device this described is gone: the global arena is composited
   *output*, a `VoxelLayer` owns its own bitstreams, and `DensityCompositor` blends them — which
   is what removed the need for the tree to start from whatever bytes the page already held.

2. **Migration makes each modifier a ROOT, not a chain of synthesised operators.** Roots already
   fold left-to-right onto the base, each joined by its own operator (§11.3), so carrying the old
   `blendMode` on the root join reproduces the flat stack exactly with no entity churn. Still
   left-deep, so every migrated scene runs on the accumulator fast path.

**The legacy path still exists, and deliberately.** `blendMode` and `layerOrder` are still on the
shape components, and `RockModifierSystem` still dispatches any entity that carries a shape and
**no** `VoxelNodeComponent`. What changed is that the two sets are now disjoint: the editor's
reconciliation skips tree nodes outright, so nothing is applied twice. §1.1's deletion of those
fields and §5.1's deletion of the placement registry are **step 7**, and they are gated on the
step-4 differential test — a GPU comparison of the two paths over the same scene — which does not
exist yet. Deleting the working dispatcher before that test can confirm its replacement would make
a silent regression undetectable.
**Scope:** replace the flat, order-sorted CSG *stack* with a true **expression tree** of
operator and primitive nodes; compile that tree **per chunk** against the chunk's AABB;
evaluate the compiled program on the GPU through a **bytecode interpreter** rather than one
kernel launch per modifier.

> **Revision 2 (§9–§12)** adds, on review feedback: the CPU-side transform cascade (§9 — the
> GPU never sees a hierarchy), the **Freeze** pipeline that collapses an AST branch into a static
> voxel layer (§10), and voxel layers as first-class Outliner roots (§11). Revision 2 **answers
> open question 1** (§8) and supersedes the "operators are transform-transparent" limitation.
> Compression and paging of frozen layers are explicitly **out of scope** and deferred to a later
> stage; §10.8 states what must be designed in now so that stage is not a retrofit.
**Audited revision:** `develop` @ `6a6c1db`
**Companion:** [docs/virtualVoxelPaging/design.md](../virtualVoxelPaging/design.md) — the bake
pipeline this plugs into. Read §2.2 of that document before §4 of this one.

---

## 0. Executive summary

Today CSG is a **sorted list**. `RockModifierSystem::stampPlacementsInto()`
([rockModifierSystem.cpp:467-482](../../src/compute/svo/rockModifierSystem.cpp:467)) sorts every
placement by `(layerOrder, uuid)` and issues one kernel launch per placement, each launch doing a
read-modify-write against whatever the previous launches left in the density page. The operator
is a property of the *shape* (`VoxelCaveComponent::blendMode` defaults to `SmoothSubtract`,
[sceneComponents.h:592](../../src/scene/sceneComponents.h:592)), and the expression it composes is
implicit in the sort order.

That model can express exactly one shape of expression:

```
(((base ∘₁ S₁) ∘₂ S₂) ∘₃ S₃) …          left-deep, one operand per operator, no grouping
```

It cannot express `Subtract(Union(A, B), Union(C, D))`. It cannot express "these two caves,
smooth-unioned with each other, then subtracted as one void". It cannot reuse a shape as an
operand of two different operators. And because the operator lives on the shape, a cave is
*inherently* subtractive — the one thing the brief asks to undo.

| | Today | Proposed |
|---|---|---|
| Expression shape | left-deep chain | arbitrary tree |
| Operator lives on | the shape component | its own `VoxelOperatorComponent` |
| Evaluation order | `sort(layerOrder, uuid)` | tree topology (post-order) |
| Evaluation space | **uint8 density**, requantised at every step | **float distance**, quantised once at the root |
| GPU dispatch | N launches, N read-modify-writes, `atomicCAS` per voxel | **1 launch**, 1 plain store per voxel, no atomics |
| Per-chunk cost | every placement that overlaps the chunk | the pruned subtree that survives the chunk AABB |
| Chunk culling | per-placement bounds test | **compiled away** — the chunk's program *is* the cull |
| Intersect | scoped to the modifier's own chunks by fiat ([sceneComponents.h:274](../../src/scene/sceneComponents.h:274)) | principled: `bounds = A ∩ B`, empty outside |

### 0.1 The one claim everything else rests on

**Evaluation must move from density space into distance space.**

The current field is `uint8` density with solid = high and the isosurface at 127
([density_csg.cuh:39](../../src/kernels/density_csg.cuh:39)). Every operator today is a
quantise → combine → store against the byte already in the page, and `densityDequantise()` is
explicitly documented as lossy and saturating outside the band
([density_csg.cuh:54-62](../../src/kernels/density_csg.cuh:54)).

A stack tolerates that because each step touches the byte once. **A tree cannot.** Evaluating
`Union(Subtract(A,B), Subtract(C,D))` in density space means dequantising a saturated byte back
into a clamped pseudo-distance twice and then blending the two — and the clamp is exactly the
region a smooth blend cares about. The fillets would be wrong in a way that is invisible on a
hard union and obvious on a smooth one, i.e. in precisely the case the feature exists for.

So the interpreter keeps a **float SDF stack**, evaluates the whole expression in metres, and
calls `densityQuantise()` **once**, on the root value, immediately before the store. Three
consequences fall out, all of them improvements:

1. **No atomics.** One thread owns one voxel and produces its final value in one shot. The
   entire `atomicCAS` apparatus (`densityAtomicCsgU8` and friends,
   [density_csg.cuh:294](../../src/kernels/density_csg.cuh:294)) exists because N launches
   read-modify-write the same byte. With one launch there is nothing to race.
2. **No restore-then-restamp.** `RockModifierSystem`'s header opens with three paragraphs on why
   a moved modifier smears unless the chunk is first rebuilt back to bare terrain and every
   *other* placement re-stamped ([rockModifierSystem.h:9-30](../../src/compute/svo/rockModifierSystem.h:9)).
   That whole mechanism is a consequence of destructive accumulation. A chunk evaluated from the
   tree is written from scratch every time; there is no previous state to undo. `restoreBaseField()`,
   `rebuildAndRestamp()` and the "1b" hazard disappear.
3. **The band stops being a per-modifier parameter that must agree with its neighbours.** It
   becomes a single output parameter of the root quantisation.

The cost is that the field's *reconstruction* is no longer additive: a chunk must be evaluated
in full or not at all. Given (2), it already was.

### 0.2 What survives unchanged

Named up front, because the design leans on all of it:

- `WorldBounds` and its inverted-empty convention
  ([rockModifier.h:39-46](../../src/compute/svo/rockModifier.h:39)) — the bounds algebra in §3 is
  a lattice over exactly this type.
- `collectOverlappedChunks()` ([rockModifier.h:142](../../src/compute/svo/rockModifier.h:142)) —
  bounds → chunk set, already dilated by one voxel for the Marching Cubes corner read. Still the
  only thing that turns a box into work.
- `densityCsgReach()` ([density_csg.cuh:241](../../src/kernels/density_csg.cuh:241)) — becomes
  the compiler's box-dilation function. §3.3 makes the fact that it is *the same function* on
  both sides a load-bearing invariant.
- The `(chunkList, chunkCount, pool, lodDim, worldMin, voxelSize, params)` launch signature and
  the block-per-chunk / thread-per-column / march-in-y layout that every modifier kernel uses
  ([sphere.cu:78-107](../../src/kernels/sphere.cu:78)). The interpreter keeps it exactly.
- `VoxelBakePipeline`'s dirty set, generation counters and halo
  ([voxelBakePipeline.h:22-43](../../src/compute/svo/voxelBakePipeline.h:22)). §5.4 adds one
  reverse index to it and changes nothing else.
- The `static_assert`-across-the-language-boundary discipline of `rockContracts.h`. The bytecode
  ISA is a second, larger instance of the same problem and gets the same treatment (§4.1).

---

## 1. Phase 1 — Component and Outliner architecture

### 1.1 The node model: identity is a component, shape is a component, operator is a component

Three-layer split. An AST node entity carries **exactly one** of the shape components and
**exactly one** `VoxelNodeComponent`.

```cpp
// scene/sceneComponents.h -- engine_core, POD, serialiser-visible.

/// Present on EVERY node in a CSG tree, primitive or operator. Its presence is
/// what makes an entity part of the voxel expression at all.
struct VoxelNodeComponent {
    /// Root ordering. Only meaningful on a node with no parent -- see §1.5.
    int32_t  rootOrder = 0;

    /// Nodes are evaluated bottom-up and produce no geometry on their own; this
    /// mutes a subtree without unparenting it. A muted node compiles to EMPTY.
    bool     enabled   = true;

    /// Editor-only. Not read by the compiler.
    bool     expandedInOutliner = true;
};

/// Present on an entity that COMBINES two operands. Carries no shape.
struct VoxelOperatorComponent {
    VoxelBlendMode op = VoxelBlendMode::Union;   ///< reuses the existing enum, unchanged

    /// Operand slots, by entity UUID. 0 == empty slot. See §1.2.
    uint64_t operandA = 0;
    uint64_t operandB = 0;

    /// Smooth-min/max k in world metres, for the Smooth* operators. Moves here
    /// from the shapes: it is a property of the JOIN, not of either operand.
    float    blendRadius = 0.0f;
};
```

> **Revision 2:** an operator's `core::transform` is no longer inert. It is the frame its
> operands are authored in, cascaded into absolute transforms **on the CPU** — see §9. The
> component declarations above are unchanged by that; what changes is how `core::transform` is
> interpreted on an entity that also carries `VoxelNodeComponent`.

The shape components stay as they are, **minus two fields**. `blendMode` and `layerOrder` are
deleted from `VoxelRockComponent`, `VoxelSphereComponent` and `VoxelCaveComponent`; both are now
properties of the operator above the shape. That deletion is the "separation of form and
operation" the brief asks for, stated in the type system: after it, there is *no way* for a shape
to be inherently subtractive.

> **`VoxelCaveComponent` should not survive this.** It is documented as byte-identical to
> `VoxelSphereComponent` and separate *only* because the two reach kernels applying opposite
> operators ([sceneComponents.h:563-567](../../src/scene/sceneComponents.h:563)). Once the
> operator is a separate node that reason evaporates, and keeping both would leave two components
> that differ in nothing but which one a user happened to pick. Migration folds every cave into
> `VoxelSphereComponent` under a `Subtract` operator (§1.5), which is exactly what it always
> meant. Retain the *name* in the Outliner's "Add" menu as a preset that spawns
> `Subtract(<selection>, Sphere)` — the authoring affordance is worth keeping; the type is not.

The new primitives are three more flat PODs beside the existing ones, following the same
conventions (metres, not voxels; local space, transform applies; authoring ranges declared
adjacent):

```cpp
struct VoxelBoxComponent {
    DirectX::XMFLOAT3 halfExtents{ 4.0f, 4.0f, 4.0f };  ///< local metres, pre-transform
    float             cornerRadius = 0.0f;              ///< rounded box; 0 is a hard box
    DirectX::XMFLOAT3 centreOffset{ 0.0f, 0.0f, 0.0f };
};

struct VoxelCylinderComponent {
    float radius     = 4.0f;
    float halfHeight = 8.0f;      ///< along LOCAL +Y, matching the engine's up axis
    float cornerRadius = 0.0f;    ///< rounds the rim; 0 is a hard edge
    DirectX::XMFLOAT3 centreOffset{ 0.0f, 0.0f, 0.0f };
};

struct VoxelCapsuleComponent {
    float radius     = 2.0f;
    float halfHeight = 6.0f;      ///< half the SEGMENT length, not including the caps
    DirectX::XMFLOAT3 centreOffset{ 0.0f, 0.0f, 0.0f };
};
```

All three are exact SDFs (Inigo Quilez's standard forms), which matters for the same reason
`VoxelSphereComponent` documents at length: they are 1-Lipschitz, so the narrow-band quantisation
and every bound in §3 are valid without a fudge factor. **Do not add noise to any of them** — the
rock is the engine's noisy primitive and already exists.

### 1.2 Slots are UUIDs, and why not `entt::entity`

`operandA`/`operandB` are `uint64_t` UUIDs, matching `core::UUIDComponent`
([uuid.h:18-35](../../src/scene/uuid.h:18)) and matching how `RockKey` is already documented:

> "The editor passes the entity's UUID, so a rock keeps its identity across a save/load and
> across the Play/Stop snapshot round trip — an entt handle would not."
> — [rockModifierSystem.h:69-74](../../src/compute/svo/rockModifierSystem.h:69)

A tree edge is exactly that kind of reference: it goes in the `.scene` file and it must survive
the snapshot round trip. An `entt::entity` in a slot would be a dangling handle the first time
the editor hits Play.

The cost is a UUID → entity resolve per edge per traversal. Absorbed by a
`std::unordered_map<uint64_t, entt::entity>` rebuilt once per tree version (§1.4), not per
traversal.

**Slots are ordered and named, not a child list.** `A` and `B` are asymmetric for `Subtract`
(the whole point) and for stack-depth minimisation (§4.4). An operator with an empty slot is
legal and compiles as if that operand were `EMPTY` — which makes a freshly created operator inert
rather than an error, so the Outliner can create it before either operand is dropped in.

**Arity is fixed at two.** N-ary union nodes are a tempting convenience and are declined: they
duplicate the tree structure (`Union(A, Union(B, C))` already says it), they make smooth blending
ambiguous (smooth-min is not associative — `smin(a, smin(b,c,k), k) ≠ smin(smin(a,b,k), c, k)`),
and they turn the bytecode's arity from a constant into a field. The Outliner can still *present*
a right-leaning union chain as a flat list; that is a view concern.

### 1.3 Tree, not DAG — and cycle safety at two levels

**Each node has at most one parent.** A drop into a slot is a *move*, not a link: if the dropped
node is already in some other slot, that slot is cleared. This is enforced in the editor command,
not merely conventional.

Rejecting DAGs is a deliberate narrowing, and the reason is the Outliner rather than the
compiler. Sharing a subtree between two operators means the tree has no unique rendering as a
hierarchy, selection stops being a path, and "delete this node" acquires a refcount. The
compiler's dedupe (§3.6) recovers the only performance benefit sharing would have offered, across
chunks rather than within a tree.

**Cycles are prevented in the editor and re-checked in the compiler.** Two levels, because the
two threat models are different:

- **Editor (rejection).** `CsgTree::canParent(child, parent)` walks up from `parent` via the
  parent index; if it reaches `child`, the drop is refused and the Outliner shows the row
  disabled during the drag rather than failing on release. O(depth).
- **Compiler (containment).** The traversal carries an explicit `visiting` set. A back-edge
  compiles that operand to `EMPTY`, logs once per tree version, and continues. It does not
  assert and does not recurse forever.

The second is not redundant. A `.scene` file is user-editable text and this data reaches a
`switch` in a kernel — the same stance `toVoxelBlendMode()` already takes
([sceneComponents.h:304-311](../../src/scene/sceneComponents.h:304)). A hand-edited or
merge-conflicted scene can contain a cycle that no editor action produced, and the failure mode
of an uncontained cycle here is a stack overflow inside the bake tick.

Depth is additionally capped at `kMaxCsgDepth = 32`. Below that, §4.4's stack budget is provable;
above it, the drop is refused with a message. 32 is far past any authored tree and well inside
the Sethi–Ullman bound the interpreter's 8-slot stack supports (a *balanced* tree of depth 32 has
4 billion leaves; a *left-deep* one of any depth needs stack depth 2).

### 1.4 The tree service

Neither entt nor the components own the tree's derived state. A single non-CUDA service does,
so it can be unit-tested on a GPU-less machine exactly as `rockModifier.h` is:

```cpp
// compute/svo/csgTree.h -- no CUDA, no SvoManager, no page allocation.
class CsgTree {
public:
    /// Rebuilds the whole index from the registry. Cheap (tens of nodes); called
    /// when m_version is stale, not per traversal.
    void rebuild(const entt::registry& registry);

    uint64_t version() const;               ///< bumped by any structural or parameter edit

    const std::vector<uint64_t>& roots() const;      ///< sorted by (rootOrder, uuid)
    uint64_t parentOf(uint64_t node) const;          ///< 0 for a root
    bool     canParent(uint64_t child, uint64_t parent) const;

    /// Post-order, cycle-safe, roots in order. THE canonical evaluation order;
    /// every consumer uses this rather than walking the registry.
    const std::vector<uint64_t>& postOrder() const;

    /// §3. Filled by rebuild(), one entry per node, in postOrder.
    const std::vector<WorldBounds>& solidBounds() const;
};
```

**Slots are authoritative; `parentOf` is derived.** One direction has to be the source of truth
or the two disagree, and the ordered-named-slot direction is the one the operator semantics
require. `parentOf` is a `std::unordered_map` rebuilt in `rebuild()`. A node that appears in two
slots (only reachable through a hand-edited scene, given §1.3) keeps the first in post-order and
is cleared from the second, with a log.

### 1.5 The Outliner

The Outliner today is a flat `registry::view` walk with drag-and-drop already wired for asset
payloads ([sceneHierarchy.cpp](../../src/editor/panels/sceneHierarchy.cpp)). It gains a second
mode for CSG nodes:

```
World Outliner
├─ ✓ Terrain Canvas                        (implicit root, not an entity)
├─ ✓ ⊖ Subtract              [operator]     ← rootOrder 0
│   ├─ A ▸ ⊕ Smooth Union    [operator]  k=1.5
│   │       ├─ A ▸ ◼ Bedrock Box     [box]
│   │       └─ B ▸ ● Boulder         [rock]
│   └─ B ▸ ⬭ Tunnel                  [capsule]
└─ ✓ ⊕ Union                 [operator]     ← rootOrder 1
    ├─ A ▸ (empty)
    └─ B ▸ ▮ Pillar                  [cylinder]
```

Rules, all of them consequences of §1.2–1.3 rather than new policy:

1. **Slots are rows.** Each operator renders two fixed child rows labelled `A` and `B`, present
   whether or not they are filled. An empty slot is a drop target that reads `(empty)`, not a
   missing row — the shape of the expression should be visible before it is complete.
2. **A drop is a reparent, and it is one undoable command.** `ReparentCsgNodeCommand{ node,
   oldParent, oldSlot, newParent, newSlot }`, which slots into the existing
   `commands/editorUndo.h` machinery. Clearing the source slot is part of the same command, so
   undo restores both ends.
3. **Illegal drops are disabled during the drag, not rejected on release.** `canParent()` is
   cheap enough to call per candidate row per frame at these node counts.
4. **Right-click → "Wrap in Operator"** takes the selected node, creates an operator, puts the
   selection in slot `A`, and reparents the operator where the selection was. This is the
   ergonomic primitive that makes the tree buildable at all — building `Subtract(Union(A,B), C)`
   by dragging into empty slots is four operations; wrapping is one.
5. **Ctrl-drag on a subtree root moves the subtree.** There is no other kind of move: a node
   carries its children because the children are its slots' contents.

### 1.6 Migration — every existing scene loads as a left-deep chain, losslessly

This is the part that makes the pivot safe, and it is exact rather than approximate.

The current world is `sort(layerOrder, uuid)` applied left-to-right against a base field. That is
*already* a tree — the left-deep one. So the loader, on encountering a scene with no
`VoxelNodeComponent` anywhere:

```
nodes  := every entity with a Rock/Sphere/Cave component, sorted by (layerOrder, uuid)
acc    := CANVAS
for each shape S in nodes:
    op       := new operator entity with op = S.blendMode, blendRadius = S.blendRadius
    op.A     := acc
    op.B     := S                       (Cave -> Sphere; see §1.1)
    acc      := op
root(acc).rootOrder := 0
```

Three properties worth stating:

- **It reproduces the old world exactly**, because the loop *is* the old dispatch loop.
- **It produces the cheapest possible bytecode.** A left-deep chain has postfix stack depth 2,
  which is §4.4's accumulator form — so every migrated scene runs the fast path.
- **`layerOrder` is deleted, not migrated.** Its ordering information is now the tree's shape.
  `rootOrder` remains only to order multiple *roots*, which are implicitly unioned in sequence
  against the canvas. A single-root scene never sees it.

Serialisation: slots are written as UUID strings. Because an operator can be serialised before its
operands, load is **two-pass** — create every entity and component, then patch the slot fields —
which `sceneSerializer.cpp` already needs to do for any cross-entity reference.

---

## 2. Phase 2, part one — the bounds algebra

The chunk-pruning in §3 is only as sound as the bounds it tests, and the derivations below are
where the whole design is load-bearing. Every one of them is a **conservative over-estimate**:
the compiler is allowed to keep a node it did not need (slower, still correct) and is never
allowed to drop one it did (wrong, silent, and visible only as a shape that is missing in some
chunks and present in others — a seam that looks like a mesher bug).

### 2.1 Two boxes, not one

Conflating these is the classic error, so they get separate names and separate accessors.

| | Definition | Used for |
|---|---|---|
| **`solidBounds(N)`** | An AABB ⊇ `{ p : d_N(p) ≤ band }` — everywhere `N` writes something that is not air | the operator algebra in §2.2 |
| **`influenceBounds(N, op)`** | `solidBounds(N)` dilated by `densityCsgReach(op, band, k) − band` — everywhere `N` can change the value its **parent** produces | the prune test in §3.2, and the per-primitive early-out in §4.5 |

The dilation belongs to the *edge*, not the node: the same sphere under a hard union and under a
smooth union with `k = 4` has the same solid box and influence boxes 4 m apart. Storing the
dilation on the node would make a node's box depend on which slot it happened to be in.

**The invariant that ties the two sides together:**

> The compiler's box dilation and the kernel's per-voxel early-out must be computed by the
> **same** `densityCsgReach()`. If the compiler dilates by less than the kernel skips, it prunes a
> node the kernel would have evaluated, and the shape loses a shell exactly `reach` thick at the
> chunk boundary — visible as a hairline crack on a chunk plane and on no other geometry.

This is the same class of trap as the `CSG_*` / `VoxelBlendMode` renumbering that
[rockContracts.h:34-43](../../src/compute/svo/rockContracts.h:34) pins with `static_assert`, and
it gets the same treatment: `densityCsgReach()` moves into a header included by *both* the kernel
and (via a `__host__ __device__`-free C++ mirror) the compiler, with a unit test asserting they
agree over a sweep of `(mode, band, k)`.

### 2.2 Operator bounds — derivations

Throughout: `d_N` is the node's signed distance, negative inside; `band` is the quantisation
half-width; `k` is the operator's `blendRadius`. All primitives are 1-Lipschitz — which is what
`lipschitz = min(|scale|)` already enforces
([rockContracts.h:78-81](../../src/compute/svo/rockContracts.h:78)) — so
`{ d ≤ band + δ } ⊆ dilate({ d ≤ band }, δ)`, which is what licenses every dilation below.

| Node | `solidBounds` | Derivation |
|---|---|---|
| Primitive `P` | exact support box of `P`, dilated by `band` | §2.3 |
| `Canvas` | world XZ extent × `[minHeight, maxHeight]` from the canvas | it is a heightfield; everything below the surface is solid |
| `Union(A,B)` | `hull(solid(A), solid(B))` | `d = min(dA,dB)`, so `{d ≤ band} = {dA ≤ band} ∪ {dB ≤ band}` — **exact** |
| `SmoothUnion_k(A,B)` | `dilate(hull(solid(A), solid(B)), k)` | `smin(a,b,k) ≥ min(a,b) − k/4`, so `{d ≤ band} ⊆ {min ≤ band + k/4}`. `k/4` is the tight constant; **use `k`** to match `densityCsgReach` (§2.1) |
| **`Subtract(A,B)`** | **`solid(A)`** | `d = max(dA, −dB) ≥ dA`, so `{d ≤ band} ⊆ {dA ≤ band}`. **`B` cannot enlarge the result — ever.** |
| **`SmoothSubtract_k(A,B)`** | **`solid(A)`, undilated** | `smax(a,b,k) ≥ max(a,b) ≥ a`. The fillet a smooth subtract cuts is *inside* `A`; it rounds the wall, it does not push it outward. This is the counter-intuitive one and the one most likely to be "fixed" into a dilation that is pure waste. |
| `Intersect(A,B)` | `solid(A) ∩ solid(B)` (**empty if disjoint**) | `d = max(dA,dB) ≥ both`, so `{d ≤ band} ⊆ {dA ≤ band} ∩ {dB ≤ band}` |
| Muted / empty node | empty box | §1.1 |

The `Subtract` row is the brief's own example and it is worth spelling out why it is not merely a
heuristic: subtraction is monotone in the *wrong* direction for growth. `d_result ≥ d_A`
pointwise means the result's solid set is a **subset** of `A`'s solid set, unconditionally, for
any `B` whatsoever — including a `B` a kilometre wide. So a chunk that misses `A` misses the whole
node, and no property of `B` can change that.

The `Intersect` row is the one that is *not* like the others, and it is the same trap
`densityCsgVisitsWholeChunk()` already documents at length
([density_csg.cuh:213-229](../../src/kernels/density_csg.cuh:213)) lifted from voxels to boxes:

> For `Union` and `Subtract`, a chunk that misses operand `B` simplifies to `A`.
> For `Intersect`, a chunk that misses operand `B` simplifies to **`EMPTY`**, not to `A`.
>
> Getting this backwards produces the exact failure that function's comment describes — "the
> original field, unchanged, with a slightly softened rim" — except now at chunk granularity, so
> it manifests as an intersection that is correct near the shape and leaves the world solid
> everywhere else.

**This also retires a hack.** `VoxelBlendMode::Intersect` is currently documented as "SCOPED TO
THIS MODIFIER'S OWN CHUNKS … A literal global intersect would delete every chunk the shape does
not reach" ([sceneComponents.h:274-278](../../src/scene/sceneComponents.h:274)). That scoping is a
workaround for having no expression structure: with a tree, `Union(X, Intersect(A,B))` is air
outside `solid(A) ∩ solid(B)` and `X` survives everywhere else, because the *union* says so. The
intersect becomes globally correct and the special case is deleted.

### 2.3 Primitive bounds — the support-function forms

`solidBounds` of a primitive is its exact support box under the entity's transform, plus `band`.
Let `M` be the 3×3 linear part of the object→world matrix (rotation × scale), with `M[i][*]`
its i-th **row**, matching the convention `ellipsoidWorldBounds()` already uses
([rockModifier.h:97-113](../../src/compute/svo/rockModifier.h:97)). Half-extent along world axis
`i` is:

| Primitive | Support along world axis `i` | Norm |
|---|---|---|
| Sphere / Cave (existing) | `√( Σₖ (r·M[i][k])² )` | **L2** — Cauchy-Schwarz, already implemented |
| Rock (existing) | same, with `r → r·(1+ridgeAmplitude) + warpStrength` | L2, [rockModifier.h:70-84](../../src/compute/svo/rockModifier.h:70) |
| **Box** | `Σₖ eₖ·\|M[i][k]\| + cornerRadius·‖M[i]‖₂` | **L1** on the extents |
| **Cylinder** (local +Y axis) | `h·\|M[i][1]\| + √( M[i][0]² + M[i][2]² )·r` | mixed: L1 on the axis, L2 on the disc |
| **Capsule** (local ±Y segment) | `h·\|M[i][1]\| + ‖M[i]‖₂·r` | L1 on the segment, L2 on the cap |

> **The box is L1 and the sphere is L2, and they are not interchangeable.** Reusing the
> ellipsoid's `√(Σ(...)²)` for a box under-estimates its extent by up to √3 on a 45°-rotated cube
> — and an under-estimate is the one error direction §2 forbids: the corners of a rotated box get
> sliced off at whatever chunk plane the bound fell short of. Reusing the box's `Σ|...|` for a
> sphere is merely wasteful (up to √3 too large), which is why the mistake survives review in one
> direction and not the other.

`centreOffset` goes through the **full** affine including translation, for the reason
`ellipsoidWorldBounds` already documents: it is a local displacement, and `xf.position +
centreOffset` is only the same thing for an unrotated, unscaled entity.

Non-positive or NaN dimensions yield the default empty box, matching existing behaviour.

---

## 3. Phase 2, part two — the per-chunk compiler

### 3.1 Where it runs

The compiler is CPU-side, non-CUDA, and lives beside the other non-CUDA geometry code so it is
testable without a GPU:

```
src/compute/svo/csgTree.h/.cpp        tree service, validation, bounds  (§1.4, §2)
src/compute/svo/csgCompiler.h/.cpp    prune + fold + emit               (§3.2-3.5)
src/compute/svo/csgContracts.h        the ISA, static_asserted          (§4.1)
src/compute/svo/csgProgramCache.h/.cpp dedupe, upload, residency        (§3.6)
src/compute/svo/csgEvaluator.h/.cpp   dispatch  (replaces the stamp half of RockModifierSystem)
src/kernels/csg_eval.cu               the interpreter                   (§4)
```

It is driven from `VoxelBakePipeline`, on the CPU side of the bake job, before the density stage:
the job already carries the chunk list, and the program is one more thing the job uploads.

### 3.2 The algorithm

One post-order pass per chunk. The query box is the chunk's world AABB dilated by one voxel —
the same dilation `collectOverlappedChunks()` applies, for the same Marching Cubes corner-read
reason ([rockModifier.h:121-131](../../src/compute/svo/rockModifier.h:121)).

```
compile(node, Q) -> LocalNode:

    if node is disabled or null:                     return EMPTY
    if node is a primitive:
        return (solidBounds(node) ∩ Q ≠ ∅) ? KEEP(node) : EMPTY

    // operator
    a := compile(node.A, Q)
    b := compile(node.B, Q)

    switch node.op:

      UNION, SMOOTH_UNION:
        // an operand outside its INFLUENCE box is the identity here
        if Q ∩ influence(node.B, node.op) = ∅:  b := EMPTY
        if Q ∩ influence(node.A, node.op) = ∅:  a := EMPTY
        if a = EMPTY: return b
        if b = EMPTY: return a
        return OP(node.op, a, b)

      SUBTRACT, SMOOTH_SUBTRACT:
        if a = EMPTY:                            return EMPTY   // nothing to carve
        if Q ∩ influence(node.B, node.op) = ∅:   return a       // carving elsewhere
        if b = EMPTY:                            return a
        return OP(node.op, a, b)

      INTERSECT:
        // NOT the identity rule -- see §2.2
        if a = EMPTY or b = EMPTY:               return EMPTY
        if Q ∩ solidBounds(node.A) = ∅:          return EMPTY
        if Q ∩ solidBounds(node.B) = ∅:          return EMPTY
        return OP(INTERSECT, a, b)
```

Roots are folded left-to-right in `rootOrder` against `CANVAS`, matching §1.6.

The asymmetry in the `SUBTRACT` case is worth reading twice: operand `A` disappearing kills the
node; operand `B` disappearing leaves `A` untouched. That is §2.2's monotonicity, expressed as
control flow.

### 3.3 The simplification lattice

Every rule above is an instance of one table. Writing it out is what keeps a future operator from
being added with only half its cases:

| | `A = EMPTY` | `B = EMPTY` | `B` outside influence |
|---|---|---|---|
| `Union` | → `B` | → `A` | → `A` |
| `SmoothUnion` | → `B` | → `A` | → `A` |
| `Subtract` | → **`EMPTY`** | → `A` | → `A` |
| `SmoothSubtract` | → **`EMPTY`** | → `A` | → `A` |
| `Intersect` | → **`EMPTY`** | → **`EMPTY`** | → **`EMPTY`** |

`EMPTY` is `d = +∞` (air everywhere), so the table is just the algebra of `min`/`max` against
`+∞` — which is how it should be *implemented*, as a constant-folding pass over a uniform
`min`/`max` IR, rather than as fifteen hand-written cases. The table is the test matrix.

### 3.4 Two things that fall out for free

**(a) The 2.5D → 3D promotion rule stops being a special case.** Today, promotion is a
cave-specific mechanism: `cavePromotionBounds()` turns a cave's AABB into a chunk range, and every
chunk in it gets a real page seeded from the canvas
([sceneComponents.h:549-561](../../src/scene/sceneComponents.h:549)). Under the compiler:

> A chunk needs a 3D page **iff** its compiled program is anything other than `CANVAS` alone.

`Union(CANVAS, Rock)` needs one. `Subtract(CANVAS, Capsule)` needs one. A chunk whose program
pruned down to bare `CANVAS` does not, and stays on the 2.5D tile path at zero page cost. This is
strictly more accurate than the AABB-range promotion — a spherical cave promotes a *box* of chunks
today, and the corner chunks of that box do not intersect the sphere — and it is derived rather
than authored, so a future primitive gets it automatically.

**(b) Empty chunks are provable.** A program that folds to `EMPTY` means the chunk is air by
construction, not merely observed to be. `releaseEmptiedChunks()`
([rockModifierSystem.h:449-463](../../src/compute/svo/rockModifierSystem.h:449)) currently only
dares run in a world with no terrain, because "no placement covers this chunk" is only a proof of
air in that case. `program == EMPTY` is a proof in every case, so page reclamation generalises.

### 3.5 Cost

Per chunk: one post-order walk over `O(nodes)` with six float compares per box test. For a
50-node tree that is a few hundred nanoseconds. A 1,000-chunk edit footprint is therefore
sub-millisecond, on the CPU, off the critical path (it runs inside the bake job, not the gizmo
tick). No optimisation is warranted before it appears in a profile — but §3.6 is worth doing
anyway, for the GPU's sake rather than the CPU's.

### 3.6 Program dedupe

Neighbouring chunks overwhelmingly compile to the *same* program: a chunk in open terrain far from
every modifier compiles to `CANVAS`, and there are a great many of those. So the compiler emits
into a content-addressed cache:

```cpp
struct CsgProgramKey  { uint64_t hash; };          // FNV-1a over the opcode + param bytes
struct CsgProgramCache {
    std::unordered_map<uint64_t, uint32_t> byHash;  // hash -> slot in the device program pool
    // per-chunk: uint32 programSlot
};
```

Two payoffs, and the second is the real one:

1. Upload volume collapses to the number of *distinct* programs, typically single digits per
   edit.
2. **Chunks sharing a program can share a kernel launch**, because the program is a launch
   argument rather than per-chunk data. The dispatcher groups the job's chunk list by program
   slot and issues one launch per group — which for a typical edit is one or two launches for the
   whole job.

The cache is also the natural place to keep the **reverse index** §5.4 needs: `programSlot →
{ node UUIDs referenced }`, which is what makes invalidation a lookup instead of a sweep.

---

## 4. Phase 3 — the CUDA bytecode interpreter

### 4.1 The instruction set

Postfix (RPN), one 32-bit word per instruction, parameters in a separate 16-byte-aligned blob.
Mirrored in `src/compute/svo/csgContracts.h` and `static_assert`ed on the host side, exactly as
`rockContracts.h` does for `RockGpuParams` and for the same reason: the `.cu` cannot include a
C++ header, so the layout is written twice and only an assert stops the two drifting.

```
opcode word:
  bits  0.. 7   op
  bits  8..23   operand index -- into the param blob (leaves) or the k table (smooth ops)
  bits 24..31   reserved (material id; see §6.3)
```

```c
// --- leaves: push one SDF value -------------------------------------------
#define CSG_OP_PUSH_EMPTY     0u   // push kFarAway
#define CSG_OP_PUSH_CANVAS    1u   // push wy - canvasHeight(wx, wz)   (§4.6)
#define CSG_OP_PUSH_SPHERE    2u
#define CSG_OP_PUSH_ROCK      3u
#define CSG_OP_PUSH_BOX       4u
#define CSG_OP_PUSH_CYLINDER  5u
#define CSG_OP_PUSH_CAPSULE   6u
#define CSG_OP_PUSH_LAYER     7u   // rev 2: sample a frozen voxel layer -- §11.5

// --- binary operators ------------------------------------------------------
// Numbered as CSG_OP_BINARY_BASE + VoxelBlendMode, so the existing
// static_asserts in rockContracts.h extend to cover the ISA unchanged.
#define CSG_OP_BINARY_BASE   16u
#define CSG_OP_UNION           (CSG_OP_BINARY_BASE + 0u)
#define CSG_OP_SUBTRACT        (CSG_OP_BINARY_BASE + 1u)
#define CSG_OP_INTERSECT       (CSG_OP_BINARY_BASE + 2u)
#define CSG_OP_SMOOTH_UNION    (CSG_OP_BINARY_BASE + 3u)
#define CSG_OP_SMOOTH_SUBTRACT (CSG_OP_BINARY_BASE + 4u)
```

**`kFarAway = 1e9f`, not `INFINITY`.** Two `EMPTY`s can meet at a smooth operator, and
`smin` computes `fabsf(a - b)`; `INF - INF` is `NaN`, and a `NaN` propagating into
`densityQuantise` produces a byte that is neither air nor solid and is different on different
architectures. A large finite sentinel makes every operator total. This is exactly the class of
one-character trap the existing `density_csg.cuh` comments exist to prevent, and it belongs in a
comment there.

**Every operator in the ISA is `min`/`max`-shaped and reuses `density_csg.cuh` unchanged** —
`densitySmoothMin`, `densitySmoothMax` are already the float-domain functions this needs. The
*only* new code in the operator path is that the results are kept in floats instead of being
requantised. `densityCsgCombine()` is not called; its density-space wrapper is exactly what §0.1
removes.

### 4.2 Program layout

```cpp
struct alignas(16) CsgProgramHeader {   // 16 B
    uint16_t opCount;
    uint16_t leafCount;
    uint8_t  maxStackDepth;   // proven by the compiler, §4.4
    uint8_t  form;            // 0 = accumulator (depth <= 2), 1 = general stack machine
    uint16_t flags;           // bit 0: needs canvas texture bound
    uint32_t paramBytes;
    uint32_t hash;
};
```

Device layout, one contiguous blob per program slot:

```
[ CsgProgramHeader | uint32 ops[opCount] | pad to 16 | leaf params, 16B-aligned ]
```

Leaf params are per-shape structs. Each is prefixed by a **6-float influence box** used by the
per-leaf early-out in §4.5, then the shape's existing GPU params:

```cpp
struct alignas(16) CsgLeafHeader {  // 32 B
    float boxMin[3], boxMax[3];     // influenceBounds -- WORLD metres
    uint32_t shapeOp;               // redundant with the opcode; asserted, not read
    uint32_t _pad;
};
// followed by e.g. SphereGpuParams (existing, 64 B) or RockGpuParams (existing, 96 B)
```

A 16-leaf program with rocks is under 2 KB. That number is what makes §4.3 work.

### 4.3 The kernel

```
csg_eval_chunk_kernel(chunkList, chunkCount, program, pool, lodDim,
                      worldMin, voxelSize, band, canvasTex, canvasParams)
```

Launch shape is **unchanged** from every existing modifier kernel: one block per chunk, threads
`(32, 32)`, each thread owning one `(x, z)` column and marching `y`
([sphere.cu:70-76](../../src/kernels/sphere.cu:70)). Keeping it identical is not laziness — the
density index is `y*1024 + z*32 + x`, so consecutive `threadIdx.x` are consecutive addresses and
the stores coalesce, and every other kernel in the pipeline (mips, extraction, encode) already
assumes this decomposition.

```
1. Block cooperatively copies the whole program (header + ops + params) into
   extern __shared__.  ~2 KB, one memcpy-shaped strided load, __syncthreads().

2. Each thread computes its column's world (wx, wz).

3. for ly in 0..lodDim-1:
       wy := worldMin.y + gy * voxelSize
       d  := evaluate(sharedProgram, wx, wy, wz)      // §4.4
       chunkBase[ly*1024 + lz*32 + lx] = densityQuantise(d, band)
```

Step 1 is why the program lives in shared rather than `__constant__`. Constant memory would be a
better *access* pattern — every thread in a warp reads the same opcode, which is what the constant
cache broadcasts — but it is 64 KB total and set per launch, so a batched multi-chunk launch could
not give each chunk its own program. Shared memory gets the same broadcast behaviour (a
warp-uniform shared read is conflict-free), costs one cooperative load amortised over 32 voxels
per thread, and leaves the program per-*block* so one launch can cover a whole chunk group. With
§3.6's dedupe, the groups are large.

Note step 3 is a **plain store**. No `atomicCAS`, no read of the existing byte, no dependence on
launch order.

### 4.4 The stack, and the honest answer about registers

The evaluator:

```c
float stack[CSG_MAX_STACK];      // CSG_MAX_STACK = 8
int   sp = 0;

for (uint32_t i = 0; i < hdr.opCount; ++i) {
    const uint32_t word = s_ops[i];
    const uint32_t op   = word & 0xFFu;
    const uint32_t idx  = (word >> 8) & 0xFFFFu;

    if (op < CSG_OP_BINARY_BASE) {
        stack[sp++] = evalLeaf(op, idx, wx, wy, wz);          // §4.5
    } else {
        const float b = stack[--sp];
        const float a = stack[--sp];
        stack[sp++]   = applyBinary(op, a, b, s_k[idx]);
    }
}
return stack[0];
```

**Stack depth is proven at compile time, not hoped for.** The compiler computes the Ershov number
of the local tree — `depth(leaf) = 1`, `depth(op(a,b)) = (da == db) ? da+1 : max(da,db)` — and
writes it into the header. Two facts make `CSG_MAX_STACK = 8` more than sufficient:

- A **left-deep** chain of any length needs depth **2**. Every migrated scene (§1.6) is left-deep.
- A **balanced** tree needs depth `⌈log₂(leaves)⌉ + 1`, so 8 covers 128 leaves.

For `Union` and `Intersect` (commutative), the compiler applies Sethi–Ullman ordering — emit the
deeper operand first — which is free and reduces depth on skewed trees. `Subtract` is not
commutative and is emitted in slot order. A program that would exceed 8 is refused at compile
time and the chunk falls back to two passes (evaluate the deep subtree, store, re-read as a leaf);
given the depth cap in §1.3 this path is defensive and is expected never to run.

**The uncomfortable part, stated plainly:** `stack[sp]` with a runtime `sp` is a
dynamically-indexed local array, so nvcc places it in **local memory**, not registers. At
`CSG_MAX_STACK = 8` that is 32 B/thread; at 1024 threads/block, 32 KB per block of local traffic,
L1-backed and almost entirely L1-resident given the access locality. It is a real cost and it is
not a fatal one — but it is worth removing for the common case, which is the point of the
`form` field:

> **`form == Accumulator` (depth ≤ 2) is a separate, unrolled evaluator with two named
> `float` registers and no array at all.** Every migrated scene and, empirically, most authored
> trees take it. The general stack machine is the fallback for genuinely branchy expressions.

Two evaluators sharing one opcode set and one `applyBinary()`, selected by a branch that is
uniform across the entire launch. This is the same shape as `densityCsgCombine()`'s existing
"hard is smooth with k forced to zero" argument: one implementation of the semantics, two dispatch
paths, so they cannot drift.

### 4.5 The per-leaf early-out

Each leaf's params carry its **influence** box (§2.1). Before evaluating an expensive SDF:

```c
if (wx < box.minX || wx > box.maxX || ... ) { stack[sp++] = kFarAway; continue; }
```

Correctness: outside the influence box the leaf's true distance exceeds the parent's reach, so
`min`/`max`/`smin`/`smax` against it are the identity — which `kFarAway` reproduces exactly. For
`Intersect`, `max(a, kFarAway) = kFarAway` = air, which is also exactly right (a voxel outside one
operand of an intersection *is* air), and is why the sentinel is universally safe rather than
needing a per-operator identity.

This is the direct descendant of the `skipRadius` test every modifier kernel already does
([sphere.cu:126-133](../../src/kernels/sphere.cu:126)) — generalised from a sphere to a box and
from a kernel to a leaf. It matters most for `CSG_OP_PUSH_ROCK`, which is four octaves of fBm plus
a domain warp. Divergence is low because a warp covers 32 contiguous `x` in a single column.

### 4.6 The canvas leaf, and the one place the SDF is not a real distance

`CSG_OP_PUSH_CANVAS` returns `wy − surfaceHeight(wx, wz)` — a **vertical** distance, sampled from
the same canvas texture and with the same half-texel convention `canvas_seed_chunks_kernel` uses
([terrain_canvas.cu:349-379](../../src/kernels/terrain_canvas.cu:349)).

That value is **exact at the zero crossing** — it is zero exactly where the surface is — so hard
`Union`, `Subtract` and `Intersect` against terrain are exact. But on a slope it **over-estimates**
`|d|` by `1/cos θ`, so it is not 1-Lipschitz, and two things follow:

1. Smooth blends against terrain produce a slightly *narrower* fillet on steep ground than on
   flat. Noticeable where a boulder is smooth-unioned into a cliff.
2. §2's dilation arithmetic assumes 1-Lipschitz. Over-estimating `|d|` is the *safe* direction for
   bounds (the surface is closer than the value claims, never further), so the bounds stay
   conservative. No correction needed there.

The fix for (1) is standard and cheap: divide by the gradient magnitude,
`d ≈ (wy − h) / √(1 + (∂h/∂x)² + (∂h/∂z)²)`, using height derivatives the canvas can produce from
the texels it already samples. **Recommendation: ship without it, measure, add it behind the
`flags` word if the cliff case reads badly.** It is a first-order correction to a term that is
already exact where it matters most.

Note the base field is *no longer seeded then overwritten*. `canvas_seed_chunks_kernel`'s
promotion role (§3.4a) survives for the streaming path, but inside the interpreter the canvas is a
leaf like any other — which is what makes `Subtract(Sphere, Canvas)` (a shape with the ground bitten
out of it) expressible at all, and it currently is not.

### 4.7 What this replaces

For a 32-chunk bake job with 8 modifiers overlapping:

| | Today | Proposed |
|---|---|---|
| Density kernel launches | 1 restore + 8 stamps = **9** | **1** (or 1 per program group, §3.6) |
| Passes over each chunk's 32,768 voxels | 9 | **1** |
| Atomic CAS operations | up to 8 × 32,768 per chunk | **0** |
| Host-side sort per stamp | `O(n log n)` per chunk list | compile-time, cached, deduped |
| Modifiers evaluated per chunk | every one whose AABB overlaps | only those surviving the prune |

The per-voxel work goes *up* (a tree evaluation instead of one SDF), and the number of times each
voxel is touched goes down by the number of modifiers. For any chunk with more than one modifier
in it, that is a straight win; for a chunk with exactly one, it is a wash; and the launch-count
and atomics columns are win-only.

---

## 5. Integration with the existing pipeline

### 5.1 What `RockModifierSystem` becomes

It splits along a line that is already visible in it. The **registry** half (placements, keys,
footprints, `chunksCoveredByPlacements`) is superseded by `CsgTree` + `CsgCompiler`. The
**dispatch** half (page materialisation, mip regeneration, the device chunk list) survives as
`CsgEvaluator` with `stampPlacementsInto()` replaced by one program launch.

Deleted outright, with the reason each existed:

| Deleted | Existed because |
|---|---|
| `restoreBaseField()` | accumulation is destructive — §0.1(2) |
| `rebuildAndRestamp()` | ditto |
| `Placement::layerOrder`, `m_stackOrder`, the sort | ordering is now the tree's shape — §1.6 |
| `ModifierShape` enum | leaf opcodes — §4.1 |
| `cavePromotionBounds()` | promotion is derived — §3.4(a) |
| `densityAtomicBlendU8` / `SubtractU8` / `CsgU8` | one writer per voxel — §0.1(1) |

### 5.2 Ordering against the streamer

`VoxelStreamer::loadChunks()` currently calls `stampPlacementsInto()` to fill a chunk flying into
the streaming radius. It calls `CsgEvaluator::evaluateInto()` instead — same signature shape, same
"never synchronises" contract ([rockModifierSystem.h:255-275](../../src/compute/svo/rockModifierSystem.h:255)),
and now with the compile step in front of it. Because the compiler is per-chunk and cached, a
streaming tick over 64 chunks is 64 cache lookups and one or two launches.

### 5.3 The bake pipeline

`VoxelBakePipeline` gains a stage before `Estimating`:

```
Compiling -> Density -> Estimating -> Meshing -> Publish
```

`Compiling` is CPU-side and synchronous within the tick (§3.5 puts it in the microseconds).
`Density` is the interpreter launch. Everything downstream is unchanged, including the halo,
the generation counters and the stale-beats-empty rule.

### 5.4 Invalidation gets *cheaper*, not more expensive

The naive worry is that a tree makes invalidation global — edit a node deep in the tree and who
knows which chunks it reached. The compiler answers that directly, because the per-chunk program
**is** a dependency record. `CsgProgramCache` keeps `programSlot → { referenced node UUIDs }`, so:

```
dirtyChunks(node N, oldBounds, newBounds) =
      { chunks whose program references N }                    // reverse index, exact
    ∪ collectOverlappedChunks(config, newBounds)               // where N has just arrived
```

The first term is exact and needs no geometry. The second is needed only because a node moving
*into* a region appears in no existing program there. This is strictly tighter than today's
`old footprint ∪ new footprint`, which over-reports whenever a modifier was pruned by an
overlapping subtract.

Structural edits (reparenting) invalidate the union of the affected subtree's bounds, which is
`solidBounds` of the highest changed ancestor — one box lookup.

---

## 6. Risks

Ranked by how quietly they fail.

**R1 — A bound that under-estimates.** The one error §2 forbids, and the only one that produces a
*correct-looking* world with pieces missing in some chunks. The box primitive's L1-vs-L2 support
(§2.3) is the most likely instance. **Mitigation:** a randomised property test per primitive —
sample 100k points inside the shape under random transforms, assert every one is inside the
computed box. This is a pure-CPU test and belongs in `tests/suites/test_csg_bounds.cpp`.

**R2 — The compiler's reach and the kernel's reach drift.** §2.1's invariant. Fails as a hairline
crack on chunk planes, only for smooth operators, only at certain `k`. **Mitigation:** one
`densityCsgReach` definition, a host mirror, and a test sweeping `(mode, band, k)` asserting
equality. Same discipline as the `CSG_*` asserts already in `rockContracts.h`.

**R3 — `Intersect` pruned as if it were `Union`.** §2.2. Produces a world that is solid
everywhere the intersection is not, which reads as "the CSG deleted itself" rather than as a
pruning bug. **Mitigation:** the §3.3 table *is* the test matrix; every cell gets a case.

**R4 — Smooth-operator non-associativity surprises users.** The old stack forced left
association; the tree lets a user build `Smooth(A, Smooth(B,C))`, which genuinely differs from
`Smooth(Smooth(A,B), C)`. This is correct behaviour and will be reported as a bug.
**Mitigation:** documentation, and an Outliner that never silently re-associates. Do not "fix" it.

**R5 — Local-memory stack cost at high occupancy.** §4.4. Measurable, bounded, and mitigated by
the accumulator form. **Mitigation:** measure `local_load_throughput` on a depth-6 tree before
deciding the general path needs more than it has.

**R6 — Cycle through a hand-edited scene.** §1.3. Contained by the compiler's `visiting` set, but
only if that set is actually there; it is the sort of guard that gets removed as "unreachable".
**Mitigation:** a test that loads a scene file with a deliberate cycle and asserts the world
compiles to `EMPTY` for that subtree and logs, rather than hanging.

**R7 — Migration silently changes an existing scene.** §1.6 claims exactness. It is exact for the
*expression*, but §0.1 changes the *arithmetic* — float composition instead of requantisation at
each step — so surfaces will move by sub-voxel amounts. **Mitigation:** a differential test
against `VoxelSphereComponent`, which exists precisely to be a ground truth
([sceneComponents.h:458-484](../../src/scene/sceneComponents.h:458)): assert the new path's error
against the analytic sphere is **smaller** than the old path's. It should be, because it does
strictly less quantisation. If it is not, something is wrong that a visual check would not have
found.

---

## 7. Implementation order

Each step is independently verifiable; nothing after step 1 requires the previous UI to exist.

| # | Step | Verifiable by |
|---|---|---|
| 1 | `WorldBounds` algebra + support functions for Box/Cylinder/Capsule. No components, no GPU. | `test_csg_bounds.cpp` — R1's property test |
| 2 | `CsgTree`: components, slot storage, cycle checks, post-order, bounds propagation. | `test_csg_tree.cpp` — cycles, reparenting, migration from a synthetic `layerOrder` scene |
| 3 | `CsgCompiler`: prune + fold + emit. Bytecode is *inspected*, not run. | `test_csg_compiler.cpp` — the §3.3 table, plus golden programs for hand-built trees |
| 4 | `csg_eval.cu` + `CsgEvaluator`, behind a config flag, running **alongside** the old path. | differential test: same scene both ways, compare density pages voxel-by-voxel; R7's analytic-sphere check |
| 5 | New primitive SDFs in the interpreter. | analytic tests per shape against the closed-form distance |
| 6 | Outliner tree view, slots, drag-and-drop, wrap-in-operator. | manual; this is the "does it look right" part and belongs last |
| 7 | Delete the old path and the components/functions in §5.1. | the differential test from step 4 becomes the regression gate |

**Step 4 before step 6, deliberately** — the same argument the paging document makes for
deferring its draw path. Everything up to and including the evaluator is checkable headless
against the existing implementation. The Outliner is the one part whose correctness is a
judgement, and landing it in the same pass as the evaluator would mean a UI bug and an evaluator
bug arriving together with no way to tell them apart.

---

## 8. Open questions

1. ~~**Do operators carry a transform that their operands inherit?**~~ — **answered in revision 2:
   yes, and the cascade is entirely CPU-side.** The GPU never sees a hierarchy; the ISA is
   unchanged; `OP_PUSH_XFORM` and the interpreter matrix stack are not needed and are dropped
   from consideration. See §9.

2. **Where does material assignment live?** Today the canvas writes a material channel per texel
   and modifiers do not set one. With a tree, the natural answer is that the *winning leaf* sets
   the material — which the interpreter can track (carry a parallel `uint` "provenance" stack
   alongside the float stack, updated wherever `min`/`max` picks an operand). That doubles the
   stack cost and is not needed for the first version, but the 8 spare bits in the opcode word
   (§4.1) are reserved for it.

3. **Is `Intersect` still worth keeping as an authored operator** once it is globally correct
   rather than chunk-scoped? It becomes far more powerful and far easier to use catastrophically
   (an intersect near the root deletes almost everything). Consider defaulting new operator nodes
   to `Union` and putting `Intersect` behind a confirmation, or making the Outliner show a warning
   badge on an intersect whose `solidBounds` is a small fraction of its `A` operand's.

4. **Does the compiler need a chunk-level "fully solid" fold** to match the `EMPTY` fold? A chunk
   entirely inside a primitive could skip evaluation and memset to 255. It needs an *inner* bound
   per node (the largest box known to be inside), which is a second algebra with its own
   derivations — `inner(Union)` is not `inner(A) ∪ inner(B)` as a box — and is only worth it if
   large solid volumes turn out to be common. Deferred, noted.

5. **Should the interpreter also produce the Cubes representation** in the same pass, per R2 of
   the paging document? The density is in registers at exactly the moment a shell test would want
   it, and the paging design already wants shell instances cached alongside the mesh. Costs one
   more output buffer and a per-block compaction; likely worth it, but it couples two migrations
   and should not be attempted in the same pass as either.

6. *(rev 2)* **Material provenance through a freeze.** §10 records density and nothing else, so a
   frozen layer has no per-voxel material. See §12.3.

---
---

# Revision 2

*Sections 1–8 above are unchanged except where marked. What follows refines transform handling,
adds the Freeze pipeline, and makes voxel layers first-class in the Outliner.*

---

## 9. The CPU transform cascade

**The directive: the GPU never sees a hierarchy.** All parent-child transform composition happens
on the CPU; the bytecode receives only absolute, pre-composed transforms and absolute world
bounds. Everything below follows from that, and the pleasant surprise is how much it *removes* —
§9.7.

### 9.1 Local is authored, global is derived

> On an entity carrying `VoxelNodeComponent`, `core::transform` is the **local** transform,
> expressed in its parent operator's frame. On a root, the parent frame is identity, so local and
> global coincide.

The reinterpretation is scoped to CSG nodes. A mesh entity's `core::transform` is still world;
nothing in the renderer, physics or gizmo changes for anything that is not a CSG node.

**Migration (§1.6) stays exact** because the operators the migration synthesises are given
**identity transforms**. Every primitive in a migrated scene therefore has an all-identity parent
chain and its global equals its authored local, byte for byte. This is a requirement on the
migration code, not an observation about it.

### 9.2 The cached global is a 3×4 affine — it cannot be TRS

**TRS ∘ TRS is not TRS.** A parent with non-uniform scale above a rotated child composes to a
matrix with **shear**, and `(position, rotation, scale)` has nowhere to put it. This codebase
already knows: `transform::eulerFromRotationMatrix` carries the warning explicitly —

> "`rotationMatrix` must be a pure rotation. Decompose the scale out first (XMMatrixDecompose) if
> it might carry one."
> — [transform.h:62-63](../../src/scene/transform.h:62)

Round-tripping a composed global back through TRS would silently drop the shear, and the symptom
is a child that is subtly the wrong shape only when its parent is both scaled and rotated — a
combination that is rare enough to escape review and common enough to ship.

So the cached global is a matrix. **This is not a new concept in the payload:** the GPU contract
is already `float worldToLocal[12]`, a row-major 3×4 affine
([rockContracts.h:66-69](../../src/compute/svo/rockContracts.h:66)), which `makeRockGpuParams()`
produces today by inverting and transposing the TRS. Caching a composed affine does not add a
conversion — **it removes one.**

The directive is honoured in substance: what reaches the GPU is absolute and pre-composed, with no
parent references. The refinement is only that the wire form stays the affine the kernels already
take. The *inspector* still shows and edits TRS, because the authored local value is TRS and
always will be (§9.6).

### 9.3 `ResolvedTransform`, and where it lives

```cpp
// compute/svo/csgTree.h -- cached, never authored, never serialised.
struct ResolvedTransform {
    DirectX::XMFLOAT4X4 objectToWorld;   ///< global[parent] * local, composed
    DirectX::XMFLOAT4X4 worldToObject;   ///< the inverse -- what the kernel consumes
    float lipschitz;                     ///< smallest singular value of the 3x3 linear part
    float maxScale;                      ///< largest -- the reach dilation in §2 uses it
};
```

It lives in `CsgTree` as a parallel array in **pre-order index space**, not as an entt component.
One writer, one lifetime, no way for a second copy to go stale — the same stance §1.4 takes for
`parentOf` and the bounds arrays.

**`lipschitz` needs care under composition.** Today it is `min(|scale|)`
([rockContracts.h:78-81](../../src/compute/svo/rockContracts.h:78)), which is exactly the smallest
singular value of a TRS linear part. Composed, it is not: σ_min of a product is **not** the
product of the σ_min values. Use

```
lipschitz  =  1 / ‖worldToObject_3x3‖_F        (Frobenius norm of the inverse we already have)
```

which is a valid *under*-estimate of σ_min — conservative in exactly the direction
`rockContracts.h` requires ("converts the local-space distance into a conservative (never
over-estimating) world distance"). One norm over a matrix already in hand; no SVD.

### 9.4 The update pass: two flat loops, no recursion

`CsgTree` caches **two** orderings, and they are not the same:

| Order | Guarantee | Used by |
|---|---|---|
| `preOrder()` | parent precedes child | the transform cascade (§9.4) |
| `postOrder()` | child precedes parent | bounds (§2.2) and emission (§3.2) |

```
// pass 1 -- transforms. Pre-order, so global[parent[i]] is ALWAYS already final.
for i in preOrder:
    if (!dirty[i]) continue;
    global[i] = compose(global[parent[i]], local[i]);      // identity frame for a root
    mark every child of i dirty

// pass 2 -- bounds of the dirty subtree. Post-order, bottom-up.
for i in postOrder restricted to the dirty subtree:
    solid[i] = boundsOf(i, global[i]);                     // §2.2 primitives / §2.3 operators

// pass 3 -- ancestors. Bounds only; no geometry is re-evaluated.
for a in ancestors(dirtySubtreeRoot):
    solid[a] = recombine(solid[a.A], solid[a.B]);          // the §2.2 table, nothing else
```

**Pass 1 is a linear sweep over an array, not a recursion.** Pre-order is what buys that: the
parent's global is finished before the child is reached, so there is no stack, no revisit and no
memoisation table. At the node counts involved (tens), all three passes together are a few
hundred nanoseconds, which is why this runs unconditionally at the top of the editor tick rather
than being carefully scheduled.

Pass 3 is worth noticing: an ancestor's bounds change is pure box algebra over its two children's
cached boxes. Moving a leaf deep in a tree re-derives every ancestor's bounds without touching a
single SDF.

### 9.5 The dirty rect, derived rather than guessed

> **Every operator in the ISA is pointwise in `p`.** `min`, `max`, `smin`, `smax` — none of them
> reads a neighbourhood. So the set of world points where the output can change is *exactly* the
> set where some **leaf's** value changed. No operator can propagate a change beyond it.

That gives the dirty region with no approximation:

```
dirtyWorldBox(subtree S moved) = hull( oldInfluence(S), newInfluence(S) )

dirtyChunks = collectOverlappedChunks(config, dirtyWorldBox)
            ∪ { chunks whose cached program references any node in S }   // §5.4 reverse index
```

**The case that makes the pointwise argument load-bearing:** moving operand `B` of a `Subtract`
changes the world, but changes **no ancestor's `solidBounds` at all** — §2.2 gives
`bounds(Subtract(A,B)) = bounds(A)`, independent of `B`. A dirty-rect scheme keyed on "whose
bounds changed" therefore reports *nothing* and leaves the old void behind the dragged cave, on
screen, permanently. Keying on the moved subtree's own old-∪-new influence box is correct there
and in every other case, and it is correct for a reason rather than by construction.

A parent operator's transform moving is the same rule applied to the subtree root: one box union,
one chunk collection, however many leaves are underneath.

### 9.6 The gizmo is the only place an inverse is needed — and the shear question, settled

A gizmo produces a **world** transform; the authored value is **local**:

```
newLocal = inverse(global[parent]) * newWorld        →  decompose to TRS  →  core::transform
```

The decomposition is exact only if the result has no shear. Rather than detect-and-refuse, remove
the possibility:

> **Operator nodes are restricted to uniform scale** in the inspector and the serialiser.

The justification is not merely convenience. Non-uniform stretching is what *primitives* are for —
it is literally how a tunnel is authored today, by scaling an ellipsoid
([sceneComponents.h:570-572](../../src/scene/sceneComponents.h:570)) — and a primitive is a leaf,
so its non-uniform scale never has a rotated child beneath it to shear. Constraining the operator
therefore costs no expressive power and makes every composition in the tree exactly decomposable.
The consequence is that the gizmo, the inspector, the serialiser and undo all stay in TRS, and the
matrix exists only in the cache.

The uniform-scale constraint is enforced in one place (the operator's inspector clamp) and
asserted in `CsgTree::rebuild()`, because a hand-edited `.scene` file can carry anything.

### 9.7 What the GPU stops receiving

| | Without the cascade | With it |
|---|---|---|
| Leaf param block | `worldToLocal[12]` + shape params + influence box | **identical** |
| Extra opcodes | `OP_PUSH_XFORM` / `OP_POP_XFORM` | **none** |
| Interpreter state | float stack **+ a 3×4 matrix stack** | float stack only |
| Per-voxel cost per nesting level | one 3×4 transform of `p` | **zero** |
| Bytes per nested level | 48 B of matrix, per leaf, per level | 0 |

The hierarchy is **compiled out**. A leaf ten levels deep costs a leaf at the root, and §4's
interpreter, ISA, stack budget and accumulator form are all unchanged by revision 2 — which is
the strongest argument for the directive: the feature is free on the GPU because it never gets
there.

---

## 10. Freezing an AST branch into a static layer

### 10.0 It is not called "bake"

`VoxelBakePipeline` already owns that word, and it means **density → cached mesh**
([voxelBakePipeline.h:3](../../src/compute/svo/voxelBakePipeline.h:3)). This operation is
**AST → density**, one stage earlier. Two things called "bake", adjacent in the pipeline, running
on the same streams, is a naming collision that will cost someone an afternoon.

**In code and in the UI it is `Freeze`.** The user-facing button may read "Bake to Layer" if that
reads better to authors; the type is `FreezeSubtreeCommand` and the pipeline is `CsgFreezeJob`.

### 10.1 What a freeze records — and the one lossy boundary, stated honestly

A freeze records **the subtree's own field**, evaluated against an `EMPTY` base — not the
composite result at that point in the stack. The layer replaces the *node*; the parent operator
still applies afterwards, so the tree's meaning is preserved and a frozen branch can still be
subtracted, intersected or smooth-unioned by whatever sits above it.

The cost is real and needs naming: **§0.1 exists to avoid composing through a lossy dequantise,
and a freeze reintroduces exactly that, at exactly one boundary.** A frozen layer is `uint8`
density; reading it back gives a distance that saturates at ±`band`
([density_csg.cuh:54-62](../../src/kernels/density_csg.cuh:54)), and a parent `SmoothUnion` with
`k = 4 m` against a layer banded at one voxel gets a fillet computed from clamped garbage.

The mitigation is the band itself, and it costs nothing:

> A layer records its **own** `bandMetres`, chosen at freeze time as
> `max(voxelSize, maxAncestorBlendRadius + voxelSize)`, and `CSG_OP_PUSH_LAYER` dequantises with
> the layer's band rather than the world's.

A wider band trades near-surface precision for reach — and the near-surface precision that
matters is the *mesher's*, which reads the composited runtime field, not the layer. So the trade
lands entirely on the side that can afford it. The band is stored per layer precisely so this is
a per-layer decision rather than a global one.

**Corollary worth stating in the UI:** freezing a branch and then raising an ancestor's
`blendRadius` above the layer's recorded band degrades that blend. The inspector should warn, and
offer re-freeze.

### 10.2 Storage, and the numbers that motivate the deferred stage

- **Aligned to the world macro-chunk grid**, LOD0 32³ pages, mips regenerated (§10.3 step 4).
- **Sparse.** A page exists only where the subtree is non-air. Interior chunks collapse to
  `SVO_PAGE_SOLID` and empty ones to `SVO_PAGE_EMPTY` — existing states
  ([svoManager.h:37-41](../../src/compute/svo/svoManager.h:37)), zero bytes each.
- One shared page pool, **one page table per layer**. The per-layer table is what makes §11.4's
  per-chunk prune an `O(1)` lookup.

| | Per chunk | 500-chunk branch | 10,000-chunk cave system |
|---|---|---|---|
| LOD0 | 32,768 B | 16.0 MiB | 320 MiB |
| + LOD1/LOD2 (×1.31, measured) | 42,944 B | **20.5 MiB** | **410 MiB** |

The right-hand column is the directive's point, quantified: **frozen layers are the largest thing
in the engine's memory budget**, larger than the 1.14 GiB of density the paging design removes is
willing to give back. Two consequences: the UI must show the estimate *before* committing
(§10.4), and the deferred compression stage is not optional (§10.8). At the codec's measured
11.76× on terrain-like volumes, that 410 MiB is ~35 MiB of host RAM — which is the whole argument
for stage 4.

### 10.3 The dispatch — it is the evaluator, pointed somewhere else

```
1. region   := solidBounds(subtree) ⊕ band   →  collectOverlappedChunks()
2. per chunk:  program := CsgCompiler::compile(subtree, chunkQ)  with base = EMPTY
               (deduped through CsgProgramCache exactly as §3.6)
3. per program group:  csg_eval_chunk_kernel  →  the LAYER's pool, not the world pool
4. regenerateMips over the layer's chunk list                      (existing kernel, unchanged)
5. collapse uniform pages to SVO_PAGE_EMPTY / SVO_PAGE_SOLID
6. AST swap, one undoable command                                  (§10.5)
```

**Step 3 is the same kernel with a different output pointer.** That is the entire GPU cost of the
feature: freezing is the interpreter aimed at a different pool. Nothing new is written for the
device.

Scheduling: a `CsgFreezeJob` runs through `VoxelBakePipeline`'s existing slot and event machinery,
chunk-group by chunk-group across frames, polled with `cuEventQuery` and **never**
`cuStreamSynchronize`d on the editor thread — the discipline that header already enforces and
documents ([voxelBakePipeline.h:9-10](../../src/compute/svo/voxelBakePipeline.h:9)). A
10,000-chunk freeze is therefore a progress bar with a Cancel button, not a hang.

### 10.4 The editor action

**"Freeze to Layer…"** on the inspector of any node (operator or primitive), and in the Outliner's
right-click menu. It opens a dialog **before** anything runs:

| Field | Default | Why it is in front of the user |
|---|---|---|
| Target | New Layer | or merge into an existing layer |
| Name | the node's name | it becomes an Outliner row |
| **Estimated cost** | *e.g.* `1,940 chunks · 84 MiB` | §10.2 — 410 MiB must never be a surprise |
| LOD mask | all three | the mesher reads all three |
| Layer band | `max(voxelSize, maxAncestorK + voxelSize)` | §10.1, pre-filled and overridable |
| Source nodes | **Keep, disabled** | §10.6 — this is the cheap way back |

Defaulting to *keep the source subtree, disabled* is the important one. A disabled subtree costs
nothing (it compiles to `EMPTY`, §3.3), survives a save, and is the only way to re-author a frozen
branch — because there is no unfreeze.

### 10.5 The swap, and the assertion that guards it

On completion, one `FreezeSubtreeCommand` in the existing `commands/` undo stack:

1. create the layer entity with `VoxelLayerComponent` + `VoxelNodeComponent`
2. install it in the parent slot the subtree occupied (or as a root, §11.3)
3. disable or delete the source subtree
4. bump the tree version → every chunk in the region recompiles and re-evaluates

> **The debug-build invariant:** after the swap, the region's density must be **byte-identical**
> to before wherever the parent operator is hard (`Union`/`Subtract`/`Intersect`) and the layer's
> band equals the world band; and within half a voxel at the isosurface wherever a smooth
> ancestor is involved.

This is a differential check the engine can run against itself, and it is the only cheap way to
catch the two failures that otherwise ship silently: a freeze that recorded the composite instead
of the subtree, and a freeze that recorded the subtree against the canvas instead of against
`EMPTY`. Both produce a world that looks *plausible* immediately after freezing and diverges the
moment anything above the layer is edited.

### 10.6 Undo, and the absence of unfreeze

**There is no unfreeze.** Density → AST is not invertible, and pretending otherwise (fitting
primitives to a volume) is a different project.

Undo restores the AST branch and drops the layer. The lifetime rule that makes it safe:

> A frozen layer's pages are owned by the **undo record**, not by the layer entity, until the
> history trims past the freeze.

Without it: undo restores the branch, the layer's pages go back to the pool and are reused by the
next edit, and a redo resurrects a layer whose page table points at someone else's density —
corruption that appears one user action after the action that caused it. Page release fences on
**history trim**, not on the swap. This is the same deferred-release discipline `SvoManager`
already splits `retirePage()` from `releasePageIndex()` for
([svoManager.h:260-272](../../src/compute/svo/svoManager.h:260)).

### 10.7 What this settles in the paging design

The companion document says, of the codec being an optimisation rather than an authority:

> "Design for the day this stops being true. The instant a freeform 3D sculpt brush exists —
> density the registry does not describe — the bitstream *becomes* the authority and the save
> format."
> — [paging design §3.4](../virtualVoxelPaging/design.md)

**Freezing is that day, and it arrives before the sculpt brush does.** So that document's open
question 3 — *"Is the CSG registry the authority indefinitely?"* — is answered: **no.**

Three consequences propagate into it immediately:

1. A frozen layer's density is **not regenerable** from the scene graph. It *is* scene data.
2. L2 eviction may **never** discard a frozen layer's bitstream — the "never evict a bitstream
   that is the only copy of user data" rule now has a concrete referent.
3. The `.scene` file gains a compressed volume payload (or a per-layer sidecar). That is a
   serialiser change, and it should be planned in the same stage as the codec work, not after it.

### 10.8 Deferred: compression and paging — what must exist now

Per the directive, no codec work in this stage. What the layer's storage layout must get right
**now**, because each of these is cheap today and a rewrite later:

```cpp
struct VoxelLayerChunk {          // 24 B, one per occupied chunk
    uint32_t macroIdx;
    uint32_t pageIndex;           // or SVO_PAGE_EMPTY / SOLID / (stage 4) COMPRESSED
    uint32_t bitstreamOffset;     // stage 4 -- 0 for now
    uint32_t bitstreamBytes;      // stage 4 -- 0 for now
    uint64_t generation;
};
```

1. **Chunk-aligned and chunk-granular.** The codec's unit is one 32³ chunk; a layer stored in any
   other tiling cannot be paged at all.
2. **Indirection through the same page-state encoding**, so `SVO_PAGE_COMPRESSED = 0xFFFFFFFC`
   slots in as a fourth state rather than as a second convention. The three existing states are
   already the right shape ([svoManager.h:37-41](../../src/compute/svo/svoManager.h:37)).
3. **Contiguous, encoder-input-ordered storage.** The paging design is explicit that laying the
   arena out exactly as `encodeVolumetric()` expects "is free if designed in now and expensive to
   retrofit." A frozen layer is the largest consumer that will ever hit that path.
4. **A per-chunk `generation`**, so re-freezing into an existing layer invalidates a subset rather
   than the whole layer.

Everything else — the host arena, the VRAM hot ring, decode-on-demand, the save format — is stage
4 and touches nothing above this line.

---

## 11. Voxel layers in the Outliner

### 11.1 A layer is a node, not a parallel system

```cpp
struct VoxelLayerComponent {
    enum class Source : uint8_t { Canvas, Frozen, Imported };
    Source   source     = Source::Frozen;
    float    bandMetres = 0.0f;          ///< the layer's own quantisation -- §10.1
    uint32_t lodMask    = 0x7;
    uint64_t contentGeneration = 0;      ///< bumped by a re-freeze
    // storage handle -> the VoxelLayerChunk table (§10.8); not serialised inline
};
```

The entity **also** carries `VoxelNodeComponent`, so a layer has `rootOrder` and `enabled`, and it
can sit in an operator's slot like anything else. That is the whole of the integration:

> There is no layer *system*. There is a **leaf that reads voxels instead of evaluating an SDF**,
> and the Outliner's "Voxel Layers" section is a view of the tree's roots.

Everything in §1–§3 — reparenting, cycle checks, pruning, the simplification lattice — applies to
layers without a single special case.

### 11.2 The terrain canvas becomes an entity

Today the canvas is implicit: `TerrainCanvas` plus a stack of `VoxelHeightmapComponent`s, with no
node in the tree, and the compiler synthesises `CANVAS` as the base (§1.6, §3.2). Promote it to
one entity with `VoxelLayerComponent{ source = Canvas }` and `rootOrder = INT32_MIN`.

Worth the churn for three reasons:

1. **The base becomes visible, disableable and reorderable.** "Turn the terrain off" is currently
   not expressible; it becomes an eye toggle.
2. **`Subtract(Sphere, Canvas)`** — a shape with the ground bitten out of it — becomes
   expressible the moment the canvas can sit in a slot. Today it is not, at any price.
3. **One list, not two.** A separate layer panel and a CSG tree would have to be kept in sync by
   hand, and the first thing a user would ask is to drag between them.

The canvas leaf still compiles to `CSG_OP_PUSH_CANVAS`, not `PUSH_LAYER` — it is a heightfield
with its own sampling and its own caveat (§4.6), not a voxel volume. **Two opcodes, one Outliner
concept**, which is the correct place for that seam to sit.

### 11.3 The Outliner

```
World Outliner
▼ Voxel Layers                                   ← the roots, in rootOrder, folded top to bottom
  ├─ 👁 ▦ Terrain Canvas      [canvas]   ⊕
  ├─ 👁 ▦ Cavern System       [frozen]   ⊖    20.5 MiB · 512 chunks
  ├─ 👁 ▦ Ruins               [frozen]   ⊕    84.0 MiB · 1,940 chunks
  └─ 👁 ⊖ Subtract            [operator] ⊕                        ← the live procedural tree
        ├─ A ▸ ⊕ Smooth Union [operator] k=1.5
        │        ├─ A ▸ ◼ Bedrock            [box]
        │        └─ B ▸ ● Boulder            [rock]
        └─ B ▸ ⬭ Tunnel                      [capsule]
```

- **Roots *are* the layer stack.** The `⊕`/`⊖` column is each root's join against the running
  accumulator, which needs two fields on `VoxelNodeComponent`, read only when the node has no
  parent:
  ```cpp
  VoxelBlendMode rootOp          = VoxelBlendMode::Union;
  float          rootBlendRadius = 0.0f;
  ```
  This is what lets a frozen cave system be a **carve** layer rather than an additive one — the
  natural thing to want from a frozen void, and impossible if roots were unconditionally unioned.
- **Frozen rows carry their cost.** §10.2's numbers belong where the user can see them
  accumulate, not in a profiler.
- **The eye toggle is `enabled`, and it compiles to `EMPTY`** (§3.3). Hiding a 410 MiB frozen
  layer is a tree-version bump and a recompile — instant, and it touches no memory.
- **Dragging a layer into an operator slot** stops it being a root; the Voxel Layers section
  shrinks by one row and the layer appears under the operator. Same `ReparentCsgNodeCommand`
  as §1.5. No special case, which is the point of §11.1.

### 11.4 How the compiler treats a static layer

Three rules. Two of them are strictly better than anything the procedural path can do.

**(1) Roots fold left to right — and it stays on the fast path.**

```
acc := PUSH_CANVAS
acc := rootOp₁(acc, PUSH_LAYER₁)
acc := rootOp₂(acc, PUSH_LAYER₂)
acc := rootOp₃(acc, ⟨procedural root⟩)
```

That is a **left-deep chain**, i.e. postfix stack depth 2, i.e. §4.4's accumulator form with two
named registers and no local-memory array. **Adding frozen layers does not move a scene off the
fast path** — which is the answer to the obvious worry that layers make the interpreter more
expensive. They make it cheaper: a frozen subtree that was fifteen leaves is now one.

**(2) Prune by page table, not by bounding box.**

A layer's `solidBounds` is the box of its occupied chunks, and the compiler barely needs it,
because it can ask a better question:

> *Does this layer have a page for this chunk?* `SVO_PAGE_EMPTY` → the leaf folds to `EMPTY` for
> that chunk. `SVO_PAGE_SOLID` → it folds to a constant. `O(1)`, exact, no geometry.

This is strictly tighter than any AABB test, and it is the one place the static representation
**beats** the procedural one: a frozen cave system snaking across the world has an AABB covering
everything and a page table that is mostly empty. The procedural path has no equivalent — a
`Capsule`'s bounds are all the compiler can know about it.

**(3) A chunk whose whole program is one layer leaf need not be evaluated at all.**

The density already exists, in that layer's pool, at that chunk, at the right alignment. The
world page can **alias** the layer page instead of being written — collapsing the common case
(most of a frozen structure is not being edited this frame) from a kernel launch to a page-table
entry.

Listed as an optimisation rather than as the design, for one reason: aliased pages need
refcounting, and while the mesher only reads, the encoder in stage 4 will write. **Ship without
it.** Rule (2) already makes those chunks nearly free, and the aliasing can be added behind the
page table without touching the compiler.

### 11.5 `CSG_OP_PUSH_LAYER`, and why frozen layers are world-locked

The param block carries the layer's pool pointer, its page-table pointer, its `bandMetres` and its
grid origin. The kernel resolves the voxel through the same `getVoxelDensityLOD()` path every
other kernel in the engine uses ([svo_sampler.cuh](../../src/kernels/svo_sampler.cuh)), then
dequantises with the layer's own band.

**The access pattern is the reason for a restriction that is worth stating loudly:**

> **A frozen layer has no transform.** It cannot be moved, rotated or scaled after freezing.

When the layer's grid is aligned to the world grid — which §10.2 requires — the leaf reads *this
thread's own voxel* from a co-located page: **one coalesced load**, the same memory shape as the
read-modify-write the old stamping kernels performed. Allow the layer to be transformed and the
same leaf becomes a **trilinear gather across up to eight pages**, and the interpreter's cost goes
from one load to eight plus the page-table resolves.

This is not a limitation so much as a definition: **freezing collapses the transform into the
data.** That is what freezing *is*. Moving a frozen layer means re-freezing from the source
subtree (which §10.4 keeps, disabled, by default) — and the Outliner should say so plainly rather
than offering a gizmo that silently resamples a 400 MiB volume.

---

## 12. Revision 2 — risks and implementation order

### 12.1 New risks

**R8 — A stale global transform.** A local edit that does not mark the subtree dirty leaves a
child evaluating at its old position, while its *bounds* (recomputed from the same stale global)
agree with it — so the world is self-consistently wrong and no assert fires. **Mitigation:** in
debug builds, recompute all globals from scratch at the end of the tick and assert equality with
the incremental result. `O(nodes)`, negligible, and it is the only thing that catches a missed
dirty flag.

**R9 — A freeze that recorded the wrong base.** Evaluating the subtree against the canvas instead
of against `EMPTY` produces a layer that looks right immediately and is wrong the moment anything
above it changes. **Mitigation:** §10.5's differential assertion; it catches this on the first
freeze.

**R10 — Frozen pages released on the swap rather than on history trim.** §10.6. Corruption
appears one user action after its cause, which is the hardest kind to bisect. **Mitigation:** the
undo record owns the pages; assert on release that no undo record references the index.

**R11 — Freeze memory arrives as a surprise.** 410 MiB for one operation, in a build where the
paging design just finished saving 1.13 GiB. **Mitigation:** §10.4's pre-flight estimate, the
per-row cost in the Outliner (§11.3), and a soft cap with a confirmation above a configurable
threshold.

**R12 — Non-uniform operator scale reintroduces shear.** §9.6 removes it by constraint; the
constraint has to be enforced in the serialiser as well as the inspector, because a `.scene` file
is user-editable text. **Mitigation:** assert in `CsgTree::rebuild()`, and clamp rather than
refuse on load — the same stance `toVoxelBlendMode()` takes.

### 12.2 Order

Slots into §7 after step 4 (the working evaluator), because everything here needs one:

| # | Step | Verifiable by |
|---|---|---|
| 8 | Transform cascade: local/global split, `ResolvedTransform`, pre/post-order passes, dirty rects. | `test_csg_transform.cpp` — composed vs. flattened equivalence, R8's full-recompute assert, the `Subtract`-operand-B dirty-rect case from §9.5 |
| 9 | Uniform-scale constraint on operators + gizmo world→local inverse. | manual, plus a serialiser round-trip test |
| 10 | `VoxelLayerComponent`, the layer page table, `CSG_OP_PUSH_LAYER`, canvas-as-entity. | evaluator differential test: a hand-authored layer reads back identically |
| 11 | `CsgFreezeJob` + `FreezeSubtreeCommand` + the §10.5 assertion. | freeze a branch, assert the region is byte-identical; undo, assert it is identical again |
| 12 | Outliner layer section, cost readout, freeze dialog. | manual — the "does it look right" part, last, per §7 |

**Steps 8–9 could land before step 4.** They are pure CPU, they are testable against the *current*
engine by flattening a hierarchy into the existing flat placement registry, and doing them first
means the evaluator is written once against final transform semantics rather than retrofitted.
Recommended if the schedule allows.

### 12.3 Carried forward

**Material provenance through a freeze is unsolved.** §8.2 reserves eight opcode bits for a
provenance stack in the *procedural* path; a frozen layer has no per-voxel material at all,
because it records density and nothing else. Three options, in increasing cost: a single constant
`materialId` per layer (adequate, and what this design assumes); a parallel `uint8` material
volume per layer (doubles §10.2's numbers); or deferring material resolution to shading via the
layer stack. **Recommendation: constant per layer for now**, decided when the procedural
provenance question is, not before.
