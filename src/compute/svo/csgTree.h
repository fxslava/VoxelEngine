/**
 * @file csgTree.h
 * @brief The CSG expression tree's derived state: parentage, ordering, composed
 *        global transforms, bounds, and the dirty rects an edit produces.
 *
 * Neither entt nor the components own any of this. A single service does, so
 * that it can be unit-tested on a GPU-less machine exactly as rockModifier.h is
 * (tests/suites/test_csg_tree.cpp), and -- more importantly -- so that there is
 * exactly one writer for every cached value. A cached global transform sitting
 * on a component would be a second copy, and a stale global is the failure that
 * cannot be asserted against from the outside: the bounds are recomputed from
 * the same stale matrix, so the world is SELF-CONSISTENTLY wrong and nothing
 * fires.
 *
 * ============================================================================
 * WHAT THIS FILE IS FOR, IN ONE PARAGRAPH
 * ============================================================================
 *
 * The GPU never sees a hierarchy. All parent-child transform composition
 * happens here, on the CPU, in two flat loops over arrays -- pre-order for
 * transforms, post-order for bounds. What eventually reaches a kernel is an
 * absolute, pre-composed 3x4 affine and an absolute world box, with no parent
 * references and no matrix stack. A leaf ten levels deep costs a leaf at the
 * root.
 *
 * ============================================================================
 * THE TWO ORDERINGS, AND WHY THEY ARE NOT THE SAME LIST
 * ============================================================================
 *
 *   preOrder()   parent precedes child   -- the transform cascade
 *   postOrder()  child precedes parent   -- bounds, and later the emission
 *
 * Pre-order is what makes pass 1 a linear sweep rather than a recursion: the
 * parent's global is finished before the child is reached, so there is no
 * stack, no revisit and no memoisation table. Post-order is what makes pass 2
 * one: an operator's box is a function of its two children's, which are already
 * final.
 *
 * ============================================================================
 * SLOTS ARE AUTHORITATIVE; PARENTAGE IS DERIVED
 * ============================================================================
 *
 * VoxelOperatorComponent::operandA/operandB are the source of truth. parentOf()
 * is an index rebuilt from them. One direction has to be authoritative or the
 * two disagree, and the ordered-named-slot direction is the one the operator
 * semantics require -- Subtract(A,B) is not Subtract(B,A).
 *
 * @see docs/astCsg/design.md §1 (the node model), §2 (bounds), §9 (the cascade).
 */

#pragma once

#include "compute/svo/csgBounds.h"
#include "compute/svo/rockModifier.h"
#include "scene/sceneComponents.h"

#include <entt/entt.hpp>

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::svo {

    // ========================================================================
    // THE RESOLVED TRANSFORM
    //
    // Cached, never authored, never serialised. Lives in a parallel array in
    // pre-order index space rather than as an entt component, for the reason
    // given at the top of this file.
    // ========================================================================
    struct ResolvedTransform {
        /// global[parent] composed with this node's local. Absolute.
        Affine3x4 objectToWorld;

        /// The inverse -- what a kernel consumes to evaluate the shape in its
        /// own space. Cached rather than derived on demand because the
        /// Lipschitz constant below needs it anyway.
        Affine3x4 worldToObject;

        /// Conservative lower bound on the smallest singular value: converts a
        /// local-space distance into a world one without ever over-stating it.
        /// NOT min(|scale|) -- that is exact for a TRS and wrong the moment two
        /// are composed. See affineLipschitz().
        float lipschitz = 1.0f;

        /// Conservative upper bound on the largest singular value. What a reach
        /// expressed in local metres has to be multiplied by.
        float maxScale = 1.0f;

        /// The linear part could not be inverted -- a zero scale on some axis,
        /// authorable through the inspector. The node still has a position; it
        /// simply cannot be evaluated, and bounds fold to empty.
        bool singular = false;
    };

    // ========================================================================
    // ONE NODE'S AUTHORED SHAPE, LIFTED OUT OF THE REGISTRY
    //
    // ⚠️ THIS IS WHAT MAKES A CsgTree A SELF-CONTAINED SNAPSHOT, and that is a
    // THREADING requirement rather than a tidiness one.
    //
    // The compiler used to reach back through `CsgTree::registry()` and
    // `try_get<VoxelSphereComponent>(entity)` every time it resolved a leaf. That
    // is safe on the tick that owns the registry and is undefined behaviour
    // anywhere else: an `entt` pool reallocates when a component is added, so a
    // background bake compiling a chunk's program while the editor drops a rock
    // into the scene reads a dangling pointer. Nothing about that failure points
    // at the registry -- it is a shape with garbage parameters, or a crash in a
    // worker thread with the main thread's stack in the debugger.
    //
    // With the scalars copied in at rebuild() time, a tree is a VALUE: copy it,
    // hand it to a thread, and compile against it for as long as that thread
    // lives, while the editor edits the scene the next copy will be taken from.
    // `offlineVoxelizer.h` is the caller that needs this and the reason it exists.
    //
    // ⚠️ THE VALUES ARE AS AUTHORED -- FULL sizes, not half. The full-to-half
    // conversion still happens in csgCompiler.cpp and nowhere else, exactly as
    // that file's comment insists. This struct is a copy of the components, not a
    // second place the arithmetic lives.
    // ========================================================================
    struct CsgShapeSnapshot {
        /// Local-space centre offset, applied before the transform.
        float centre[3] = { 0.0f, 0.0f, 0.0f };

        /// Box FULL extents, as authored.
        float extents[3] = { 0.0f, 0.0f, 0.0f };

        float radius       = 0.0f;   ///< sphere, cave, rock, cylinder, capsule
        float height       = 0.0f;   ///< cylinder, capsule -- FULL height
        float cornerRadius = 0.0f;   ///< box, cylinder

        // --- rock only ------------------------------------------------------
        float    ridgeAmplitude = 0.0f;
        float    noiseFrequency = 0.0f;
        float    warpStrength   = 0.0f;
        uint32_t octaves        = 1;
        uint32_t seed           = 0;

        /// False when the entity carried no component for its kind, which the
        /// compiler treats exactly as it treated a failed `try_get`: the leaf
        /// does not compile and the node folds away.
        bool valid = false;
    };

    // ========================================================================
    // ONE NODE'S RESOLVED VIEW
    //
    // Everything the compiler, the Outliner and the dirty-rect machinery need,
    // flattened out of the registry so that none of them walks it. Indices are
    // into CsgTree's own arrays and are stable only until the next rebuild().
    // ========================================================================
    struct CsgNode {
        uint64_t     uuid   = 0;
        entt::entity entity = entt::null;

        /// 0 for a root. Derived from the slots, never authored.
        uint64_t parent = 0;

        /// 0 = slot A, 1 = slot B, -1 = this node is a root.
        int slot = -1;

        bool isOperator  = false;

        /// A BASE SUBSTRATE layer: the terrain canvas, or frozen density. Not a
        /// procedural layer -- see isProceduralLayer. It has no blend mode
        /// because there is nothing beneath it to blend with.
        bool isLayer     = false;

        bool isPrimitive = false;

        /// A PROCEDURAL LAYER: the wrapper that owns one AST and says how it
        /// meets everything beneath it. The only node kind that carries a blend
        /// mode, and the only one that is a compositor rather than geometry.
        bool isProceduralLayer = false;

        /// The primitive's shape. Meaningless unless isPrimitive.
        core::VoxelPrimitiveKind kind = core::VoxelPrimitiveKind::Sphere;

        /// The authored scalars for that shape. Meaningless unless isPrimitive,
        /// and `valid` is false when the entity carried no matching component.
        CsgShapeSnapshot shape{};

        /// A base substrate layer that is the TERRAIN CANVAS specifically, as
        /// against a frozen one. Read by the compiler, which used to ask the
        /// registry for `VoxelLayerComponent::source` -- see CsgShapeSnapshot on
        /// why nothing in the compile path may do that any more.
        bool isCanvasLayer = false;

        /// The operator this node APPLIES to its own two operands, and its
        /// fillet width. Meaningless unless isOperator -- contrast joinOp
        /// below, which is how this node is joined onto what is beneath it.
        /// The two are different edges and conflating them is the classic slip.
        core::VoxelBlendMode op = core::VoxelBlendMode::Union;
        float                blendRadius = 0.0f;

        /// Slot contents, by UUID. 0 is an empty slot. Operators only.
        uint64_t operandA = 0;
        uint64_t operandB = 0;

        /// The subtree a PROCEDURAL LAYER owns, by UUID, and the stack position
        /// it composites at. Meaningless unless isProceduralLayer; the blend
        /// mode itself arrives through `op`/`blendRadius`, so that every
        /// consumer reads one pair of fields whatever kind of join it is looking
        /// at.
        uint64_t layerContent = 0;
        int32_t  layerOrder   = 0;

        /// As authored on this node.
        bool enabled = true;

        /// ...and with every ancestor's `enabled` folded in. A muted node mutes
        /// its whole subtree without unparenting it, so this is what the bounds
        /// pass and the Outliner's greying both read.
        bool effectiveEnabled = true;

        /// HOW THIS NODE IS JOINED ONTO WHAT IS BENEATH IT -- its parent's
        /// operator, or a hard Union when it is a root, which is how roots are
        /// joined. This is the edge property that decides the influence
        /// dilation, and it lives on the child rather than the parent precisely
        /// so a node's influence box is a function of the node.
        core::VoxelBlendMode joinOp = core::VoxelBlendMode::Union;
        float                joinBlendRadius = 0.0f;

        /// Depth from its root; a root is 0.
        int depth = 0;

        /// True when the node carries a non-uniform scale that had to be
        /// clamped -- operators only. See §9.6: the constraint exists so that
        /// every composition in the tree is exactly decomposable back to TRS
        /// for the gizmo, and it can only be violated by a hand-edited scene.
        bool scaleWasClamped = false;
    };

    // ========================================================================
    // WHAT THE TREE NEEDS FROM OUTSIDE ITSELF
    //
    // Two numbers the registry does not carry. Passed in rather than reached
    // for, so that this class keeps depending on nothing but components and
    // geometry and stays testable with neither a world nor a GPU.
    // ========================================================================
    struct CsgTreeContext {
        /// The world's quantisation half-width, metres. It is the dilation
        /// every primitive's solid box carries, so a value that disagrees with
        /// the density stage's is a systematic under- or over-estimate of every
        /// bound in the tree.
        float bandMetres = 0.0f;

        /// Solid bounds of the terrain canvas leaf: the world's XZ extent by
        /// the height range the heightfield can occupy. It is a heightfield, so
        /// everything below the surface is solid and the box is the world's.
        ///
        /// Empty means there is no canvas, which is a legitimate state -- a
        /// scene that never asked for terrain does not get terrain -- and makes
        /// a canvas node fold to EMPTY rather than to the whole world.
        WorldBounds canvasBounds;
    };

    /**
     * @brief The context implied by a scene's global voxel settings.
     *
     * One place rather than one per caller, because both fields are derivations
     * that are easy to get subtly wrong in isolation:
     *
     *   bandMetres    kDensityBandVoxels * the voxel size taken from the X
     *                 axis. The world layout is uniform in THAT voxel size on
     *                 all three axes -- deriving a Y size from getSizeY()/gridY
     *                 is the arithmetically obvious reading and disagrees with
     *                 where the voxels are actually drawn, which
     *                 collectOverlappedChunks() documents at length.
     *
     *   canvasBounds  the world's XZ extent by the height range the heightfield
     *                 can occupy. Everything below the surface is solid, so the
     *                 box runs from the world floor up to the terrain ceiling
     *                 rather than being centred on the surface.
     */
    CsgTreeContext csgContextFromSettings(const core::GlobalVoxelSettings& settings);

    // ========================================================================
    // THE TREE
    // ========================================================================
    class CsgTree {
    public:
        /**
         * @brief Rebuilds every derived value from the registry.
         *
         * Cheap -- tens of nodes, three linear passes, a few hundred
         * nanoseconds -- which is why it runs unconditionally at the top of the
         * editor tick rather than being carefully scheduled behind a dirty
         * flag. An incremental version would be the sort of optimisation whose
         * bug is a stale global, and §12.1 R8 is what that costs.
         *
         * @param registry Read only; nothing here writes a component.
         */
        void rebuild(const entt::registry& registry, const CsgTreeContext& context);

        /// Bumped by any structural or value change rebuild() observes. A
        /// consumer that caches per-node work keys off this rather than
        /// re-deriving whether anything moved.
        uint64_t version() const { return m_version; }

        /// The context the last rebuild() ran with.
        const CsgTreeContext& context() const { return m_context; }

        /**
         * @brief The registry the last rebuild() read, or null before the first.
         *
         * ⚠️ DIAGNOSTIC ONLY, AND NOTHING ON THE COMPILE PATH MAY READ IT. The
         * compiler used to resolve every leaf's shape through this pointer,
         * which made a compile legal only on the thread that owns the scene;
         * `CsgShapeSnapshot` is what replaced it and why. A tree is now a VALUE
         * that can be copied to a worker, and a new `try_get` reached through
         * here would quietly take that back -- the failure is a torn read in a
         * background bake, which looks like a corrupt shape and points nowhere.
         *
         * The pointer is only valid while that registry lives, and a COPIED tree
         * carries a pointer into the original's world. That is safe precisely
         * because nothing dereferences it.
         */
        const entt::registry* registry() const { return m_registry; }

        // --- topology ---------------------------------------------------------

        size_t nodeCount() const { return m_nodes.size(); }

        /// Every node, in PRE-ORDER: a parent always precedes its children.
        const std::vector<CsgNode>& nodes() const { return m_nodes; }

        /// Indices into nodes(), child before parent.
        const std::vector<uint32_t>& postOrder() const { return m_postOrder; }

        /// Root UUIDs, sorted by UUID. Roots are implicitly unioned, so this
        /// order does not change the field -- it fixes the order of the emitted
        /// ops, which is what lets neighbouring chunks hash to the same program.
        /// The id is the key because it survives a save/load and the Play/Stop
        /// round trip, where an entt handle would not.
        const std::vector<uint64_t>& roots() const { return m_roots; }

        /**
         * @brief The composition order: substrate first, then every procedural
         *        layer in (layerOrder, uuid).
         *
         * THIS, NOT roots(), IS WHAT THE COMPILER FOLDS. A root is whatever has
         * no parent, which includes a bare primitive somebody dragged out of a
         * slot; a layer is the thing that has a blend mode and therefore a
         * position in the stack. The two lists have the same membership and a
         * different meaning, and conflating them is how a Subtract layer ends up
         * applied before the thing it was meant to carve.
         *
         * Base substrate layers (canvas, frozen) sort ahead of every procedural
         * one unconditionally rather than by an order field, because there is
         * nothing they could sort against: they are the bottom by construction.
         */
        const std::vector<uint64_t>& layerStack() const { return m_layerStack; }

        /**
         * @brief Does the tree contain an enabled terrain-canvas node?
         *
         * WHAT IT DECIDES: whether the TREE owns the terrain, or the seeding
         * pass does.
         *
         * With a canvas node present, the heightfield is a leaf in the
         * expression (CSG_OP_PUSH_CANVAS) and every chunk within its bounds
         * compiles a program that writes the ground itself -- so the base field
         * must be cleared to air first and left entirely to the evaluator. That
         * is the unified pipeline: one path draws the whole world.
         *
         * Without one, the terrain is not in the expression at all, and a chunk
         * still has to be seeded from the canvas the old way or the ground would
         * vanish the moment anything was edited near it.
         *
         * Turning the canvas node off therefore genuinely turns the terrain off,
         * which is the point of promoting it to an entity.
         */
        bool hasCanvasLayer() const { return m_hasCanvasLayer; }

        /// Index into nodes(), or UINT32_MAX.
        uint32_t indexOf(uint64_t uuid) const;

        const CsgNode* find(uint64_t uuid) const;

        /// 0 for a root or an unknown node.
        uint64_t parentOf(uint64_t uuid) const;

        /// Nodes in `parent`'s subtree, `parent` included, in pre-order.
        std::vector<uint64_t> subtree(uint64_t uuid) const;

        /**
         * @brief May `child` be dropped into a slot of `parent`?
         *
         * False when it would form a cycle (walking up from `parent` reaches
         * `child`), when the two are the same node, or when the result would
         * exceed kMaxCsgDepth. O(depth), which is cheap enough for the Outliner
         * to call per candidate row per frame -- so an illegal drop is a
         * DISABLED row during the drag rather than a rejection on release.
         *
         * `parent == 0` means "make it a root", which is always legal.
         */
        bool canParent(uint64_t child, uint64_t parent) const;

        /// Height of the subtree rooted at `uuid`; a leaf is 0.
        int subtreeHeight(uint64_t uuid) const;

        // --- resolved state ---------------------------------------------------

        /// Composed, absolute. Null for an unknown node.
        const ResolvedTransform* globalTransform(uint64_t uuid) const;

        /// Everywhere this node writes something that is not air. Empty for a
        /// muted node, an unknown one, or one whose shape is degenerate.
        WorldBounds solidBounds(uint64_t uuid) const;

        /**
         * @brief Everywhere this node can change the value its PARENT produces:
         *        solidBounds dilated by the parent edge's reach.
         *
         * This -- not solidBounds -- is what the prune test and the dirty rect
         * are taken over. The difference is exactly the smooth operators'
         * fillet, and using the solid box in its place truncates every blend at
         * the chunk boundary.
         */
        WorldBounds influenceBounds(uint64_t uuid) const;

        // --- invalidation -----------------------------------------------------

        /**
         * @brief World boxes that must be re-evaluated as a result of the last
         *        rebuild(), one per node that moved, changed shape, or was
         *        added, removed or restructured.
         *
         * Each entry is `hull(oldInfluence, newInfluence)` for one node.
         *
         * WHY THIS IS KEYED ON THE MOVED NODE AND NOT ON WHOSE BOUNDS CHANGED.
         *
         * Every operator in the expression is POINTWISE in p -- min, max, smin,
         * smax; none of them reads a neighbourhood -- so the set of world points
         * where the output can change is exactly the set where some LEAF's value
         * changed. No operator can propagate a change beyond it.
         *
         * The case that makes this load-bearing: moving operand B of a Subtract
         * changes the world, but changes NO ancestor's solidBounds at all --
         * bounds(Subtract(A,B)) is bounds(A), independent of B. A dirty-rect
         * scheme keyed on "whose bounds changed" therefore reports nothing, and
         * leaves the old void behind the dragged cave on screen, permanently.
         * Keying on the moved node's own old-union-new influence box is correct
         * there, and correct for a reason rather than by construction.
         */
        const std::vector<WorldBounds>& dirtyRects() const { return m_dirtyRects; }

        /// The hull of dirtyRects(), or an empty box. Convenient for a single
        /// coarse invalidation; the individual rects are strictly tighter and
        /// are what a chunk collection should use.
        WorldBounds dirtyWorldBox() const;

        /**
         * @brief dirtyRects() turned into a de-duplicated macro-chunk list.
         *
         * Composed with collectOverlappedChunks(), so the one-voxel Marching
         * Cubes dilation is applied here exactly as it is for every other edit.
         * Appended to, not cleared.
         */
        uint32_t collectDirtyChunks(const SvoWorldConfig& config,
                                    std::vector<ChunkRef>& outChunks) const;

        /// Drops the accumulated rects. Called once the consumer has queued the
        /// work; the next rebuild() starts a fresh set.
        void clearDirty() { m_dirtyRects.clear(); }

        /**
         * @brief Declares a world region's density stale, without any node having
         *        moved.
         *
         * Every other dirty rect comes from a node appearing, moving, changing
         * shape or being deleted -- rebuild() derives them by comparing the tree
         * against its previous state. This is for a change the TREE CANNOT SEE:
         * a VoxelLayer being unregistered.
         *
         * A layer is an input to the composite exactly as the CSG stack is, so
         * removing one is exactly as much a change as moving a node -- and the
         * tree has no way to notice, because nothing in it referred to the layer.
         * Without this the chunks it was compositing into keep its density until
         * something happens to evict them, which is the "wrong until you fly away
         * and come back" failure that reads as a streaming bug.
         */
        void markRegionDirty(const WorldBounds& region) {
            if (!region.isEmpty()) m_dirtyRects.push_back(region);
        }

        /**
         * @brief Every chunk the tree can write something other than air into,
         *        whether or not anything is there now.
         *
         * ================= THE FIX FOR CLIPPING IN EMPTY SPACE ==============
         *
         * The dispatcher used to decide which chunks to visit from what already
         * had density in it -- a chunk with no page was a chunk nothing could be
         * built in, so a sphere placed in open air was evaluated only where it
         * happened to overlap ground, and it was CLIPPED to the chunks the
         * terrain had already paid for. The boundary was a chunk boundary, which
         * is exactly what it looked like.
         *
         * The tree already knows better. influenceBounds() is everywhere a node
         * can change the value its parent produces, derived from the authored
         * shape and transform alone and owing nothing to the world's current
         * contents. Driving allocation from THAT means a layer whose box covers
         * empty air gets those chunks materialised and evaluated, and the AST
         * composites against air exactly as it composites against ground.
         *
         * Taken over the LAYERS rather than over every node: a layer's box is
         * its content's, so the union is the same set with an order of magnitude
         * fewer rects to collect from.
         *
         * Appended to, not cleared. De-duplicated by macro index.
         */
        uint32_t collectCoveredChunks(const SvoWorldConfig& config,
                                      std::vector<ChunkRef>& outChunks) const;

        // --- diagnostics ------------------------------------------------------

        /// Nodes dropped from the tree by the last rebuild because they sat in
        /// a cycle, exceeded kMaxCsgDepth, or were claimed by two slots. The
        /// Outliner shows them; the compiler treats them as EMPTY.
        const std::vector<uint64_t>& rejected() const { return m_rejected; }

        /**
         * @brief Recomputes every global transform from scratch and compares
         *        against the cached one. True when they agree.
         *
         * The only thing that catches a missed dirty flag, per §12.1 R8: a
         * stale global is self-consistently wrong, because the bounds derived
         * from it agree with it. O(nodes) and negligible; meant for a debug
         * build's end-of-tick assert and for the test suite.
         */
        bool verifyTransformsFromScratch() const;

    private:
        /// Signature of everything about a node that changes the world without
        /// necessarily moving a box: its parentage, its slot, its operator, and
        /// whether it is muted. Compared across rebuilds so that a structural
        /// edit dirties the region even when every bound happens to be
        /// unchanged -- Union(A,B) becoming Subtract(A,B) with B inside A is the
        /// case that would otherwise slip through.
        static uint64_t structureSignature(const CsgNode& node);

        std::vector<CsgNode>                     m_nodes;      // pre-order
        std::vector<ResolvedTransform>           m_globals;    // parallel to m_nodes
        std::vector<WorldBounds>                 m_solid;      // parallel to m_nodes
        std::vector<WorldBounds>                 m_influence;  // parallel to m_nodes
        std::vector<uint32_t>                    m_postOrder;
        std::vector<uint64_t>                    m_roots;

        /// The roots again, in composition order. See layerStack().
        std::vector<uint64_t>                    m_layerStack;
        std::vector<uint64_t>                    m_rejected;
        std::unordered_map<uint64_t, uint32_t>   m_byUuid;

        /// Local transforms as authored, kept so verifyTransformsFromScratch()
        /// can re-derive the cascade without going back to the registry.
        std::vector<Affine3x4> m_locals;

        struct PreviousState {
            WorldBounds influence;
            uint64_t    signature = 0;
        };
        std::unordered_map<uint64_t, PreviousState> m_previous;

        std::vector<WorldBounds> m_dirtyRects;

        /// See registry(). Borrowed, never owned.
        const entt::registry* m_registry = nullptr;

        CsgTreeContext m_context;
        uint64_t       m_version = 0;

        /// See hasCanvasLayer().
        bool m_hasCanvasLayer = false;
    };

} // namespace compute::svo
