#include "compute/svo/csgTree.h"

#include "compute/svo/rockContracts.h"
#include "core/logger.h"

#include <algorithm>
#include <cstring>
#include <array>
#include <cmath>
#include <unordered_set>

using namespace DirectX;

namespace compute::svo {

namespace {

    constexpr uint32_t kNoIndex = UINT32_MAX;

    // =======================================================================
    // THE SHAPE SCALARS, COPIED OUT OF THE REGISTRY ONCE
    //
    // Called from the pre-order emit, which is the last point at which this
    // class looks at an entity at all. Everything downstream -- the compiler
    // above all -- reads the copy, so a tree can outlive the registry it was
    // built from and can be compiled on a thread that does not own it. See
    // CsgShapeSnapshot.
    //
    // ⚠️ FULL SIZES, AS AUTHORED. csgCompiler.cpp halves them and is still the
    // only place that does; a `* 0.5f` here would be the second copy of that
    // conversion and the one that drifts.
    // =======================================================================
    void fillShapeSnapshot(const entt::registry& registry, entt::entity entity,
                           core::VoxelPrimitiveKind kind, CsgShapeSnapshot& out) {
        switch (kind) {
        case core::VoxelPrimitiveKind::Sphere:
            // A cave carries the same fields under a different component and has
            // always meant a sphere under a Subtract. Both resolve here, in the
            // order fillLeafShape() used to try them.
            if (const auto* sphere = registry.try_get<core::VoxelSphereComponent>(entity)) {
                out.radius    = sphere->radius;
                out.centre[0] = sphere->centreOffset.x;
                out.centre[1] = sphere->centreOffset.y;
                out.centre[2] = sphere->centreOffset.z;
                out.valid     = true;
            } else if (const auto* cave = registry.try_get<core::VoxelCaveComponent>(entity)) {
                out.radius    = cave->radius;
                out.centre[0] = cave->centreOffset.x;
                out.centre[1] = cave->centreOffset.y;
                out.centre[2] = cave->centreOffset.z;
                out.valid     = true;
            }
            return;

        case core::VoxelPrimitiveKind::Rock:
            if (const auto* rock = registry.try_get<core::VoxelRockComponent>(entity)) {
                out.radius         = rock->radius;
                out.ridgeAmplitude = rock->ridgeAmplitude;
                out.noiseFrequency = rock->noiseFrequency;
                out.warpStrength   = rock->warpStrength;
                out.octaves        = rock->octaves;
                out.seed           = rock->seed;
                out.valid          = true;
            }
            return;

        case core::VoxelPrimitiveKind::Box:
            if (const auto* box = registry.try_get<core::VoxelBoxComponent>(entity)) {
                out.extents[0]   = box->extents.x;
                out.extents[1]   = box->extents.y;
                out.extents[2]   = box->extents.z;
                out.cornerRadius = box->cornerRadius;
                out.centre[0]    = box->centreOffset.x;
                out.centre[1]    = box->centreOffset.y;
                out.centre[2]    = box->centreOffset.z;
                out.valid        = true;
            }
            return;

        case core::VoxelPrimitiveKind::Cylinder:
            if (const auto* cylinder = registry.try_get<core::VoxelCylinderComponent>(entity)) {
                out.radius       = cylinder->radius;
                out.height       = cylinder->height;
                out.cornerRadius = cylinder->cornerRadius;
                out.centre[0]    = cylinder->centreOffset.x;
                out.centre[1]    = cylinder->centreOffset.y;
                out.centre[2]    = cylinder->centreOffset.z;
                out.valid        = true;
            }
            return;

        case core::VoxelPrimitiveKind::Capsule:
            if (const auto* capsule = registry.try_get<core::VoxelCapsuleComponent>(entity)) {
                out.radius    = capsule->radius;
                out.height    = capsule->height;
                out.centre[0] = capsule->centreOffset.x;
                out.centre[1] = capsule->centreOffset.y;
                out.centre[2] = capsule->centreOffset.z;
                out.valid     = true;
            }
            return;

        case core::VoxelPrimitiveKind::Count:
        default:
            return;
        }
    }

    /// Exact equality, empty-aware. The bounds compared across rebuilds are
    /// produced by the same code from the same inputs, so an unchanged node
    /// reproduces its box bit for bit and an epsilon would only mask a genuine
    /// sub-millimetre move -- which is still a move the mesher has to see.
    bool boundsEqual(const WorldBounds& a, const WorldBounds& b) {
        if (a.isEmpty() || b.isEmpty()) return a.isEmpty() && b.isEmpty();

        return a.min.x == b.min.x && a.min.y == b.min.y && a.min.z == b.min.z
            && a.max.x == b.max.x && a.max.y == b.max.y && a.max.z == b.max.z;
    }

    /// Mixes one value into a running FNV-1a-shaped hash. Only ever compared
    /// against itself across two rebuilds, so the quality bar is "different
    /// inputs rarely collide", not cryptographic.
    inline void mix(uint64_t& hash, uint64_t value) {
        hash ^= value + 0x9E3779B97F4A7C15ull + (hash << 6) + (hash >> 2);
    }

    inline uint64_t floatBits(float value) {
        // Through the integer bit pattern rather than a cast to an integer: two
        // blend radii of 1.4 and 1.6 must not compare equal, which is exactly
        // what truncation would do.
        uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(value), "float is not 32 bits");
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }

    /// Which shape component holds a leaf's parameters, when the entity carries
    /// no VoxelPrimitiveComponent to say so.
    ///
    /// The fallback exists for one real case: an entity authored as a modifier
    /// on the old flat stack that has since been given a VoxelNodeComponent.
    /// Inferring is strictly better than bounding it to nothing, because
    /// nothing is an under-estimate -- the one error direction the bounds
    /// algebra forbids.
    bool inferPrimitiveKind(const entt::registry& registry, entt::entity entity,
                            core::VoxelPrimitiveKind& outKind) {
        if (registry.all_of<core::VoxelSphereComponent>(entity)) {
            outKind = core::VoxelPrimitiveKind::Sphere;   return true;
        }
        if (registry.all_of<core::VoxelRockComponent>(entity)) {
            outKind = core::VoxelPrimitiveKind::Rock;     return true;
        }
        if (registry.all_of<core::VoxelBoxComponent>(entity)) {
            outKind = core::VoxelPrimitiveKind::Box;      return true;
        }
        if (registry.all_of<core::VoxelCylinderComponent>(entity)) {
            outKind = core::VoxelPrimitiveKind::Cylinder; return true;
        }
        if (registry.all_of<core::VoxelCapsuleComponent>(entity)) {
            outKind = core::VoxelPrimitiveKind::Capsule;  return true;
        }

        // A cave is a sphere under a Subtract operator, which is what it always
        // meant -- the two components are documented as byte-identical and
        // separate only because the two reach kernels applying opposite
        // operators. Under a tree that reason evaporates.
        if (registry.all_of<core::VoxelCaveComponent>(entity)) {
            outKind = core::VoxelPrimitiveKind::Sphere;   return true;
        }
        return false;
    }

    /// The local transform of a node, with the operator scale constraint
    /// applied. Returns true when the authored scale had to be clamped.
    ///
    /// OPERATORS ARE RESTRICTED TO UNIFORM SCALE, and the reason is the gizmo
    /// rather than the maths. A gizmo produces a WORLD transform and the
    /// authored value is LOCAL, so the editor computes
    /// inverse(global[parent]) * newWorld and decomposes back to TRS -- which is
    /// exact only if the result carries no shear. Rather than detect and refuse,
    /// the possibility is removed: non-uniform stretching is what PRIMITIVES are
    /// for (it is literally how a tunnel is authored, by scaling an ellipsoid),
    /// and a primitive is a leaf, so its non-uniform scale never has a rotated
    /// child beneath it to shear.
    ///
    /// The constraint is enforced in the inspector, so this only ever fires on a
    /// hand-edited or merge-conflicted .scene file. Clamped rather than refused,
    /// matching the stance toVoxelBlendMode() takes on the same class of input.
    /// The largest axis wins: growing a subtree leaves it visible and its bounds
    /// conservative, where shrinking would hide geometry the author placed.
    bool uniformiseOperatorScale(core::transform& xf) {
        const float sx = std::fabs(xf.scale.x);
        const float sy = std::fabs(xf.scale.y);
        const float sz = std::fabs(xf.scale.z);

        if (sx == sy && sy == sz) return false;

        const float uniform = std::max({ sx, sy, sz });
        xf.scale = { uniform, uniform, uniform };
        return true;
    }

} // namespace

CsgTreeContext csgContextFromSettings(const core::GlobalVoxelSettings& settings) {
    CsgTreeContext context;

    // The X axis decides the voxel size on all three, because that is what
    // actually places the geometry: the mesh is drawn through a world matrix
    // that scales by the X voxel size in x, y and z alike. Deriving a per-axis
    // size instead disagrees with where the voxels are for any world that is
    // not isotropic -- and the shipping world is not.
    const float spanX = settings.worldMax.x - settings.worldMin.x;
    const uint32_t voxelsX = settings.gridX * 32u;

    if (spanX > 0.0f && voxelsX != 0) {
        context.bandMetres = kDensityBandVoxels * (spanX / static_cast<float>(voxelsX));
    }

    // The canvas is a heightfield: everything below its surface is solid, so
    // the box runs from the world floor to the terrain ceiling rather than
    // hugging the surface. The ceiling is clamped to the grid's own top --
    // terrainHeightMetres is deliberately independent of worldMax.y (the space
    // above it is headroom to build in), and a box past the grid would bound a
    // node into chunks that do not exist.
    const float floorY   = settings.worldMin.y;
    const float ceilingY = std::min(settings.worldMin.y + settings.terrainHeightMetres,
                                    settings.worldMax.y);

    if (settings.worldMax.x > settings.worldMin.x
        && settings.worldMax.z > settings.worldMin.z
        && ceilingY >= floorY) {
        context.canvasBounds.min = { settings.worldMin.x, floorY, settings.worldMin.z };
        context.canvasBounds.max = { settings.worldMax.x, ceilingY, settings.worldMax.z };
    }

    return context;
}

// ============================================================================
// REBUILD
//
// Four passes, all linear, none recursive:
//
//   1. gather + parentage      slots are authoritative; parentOf is derived
//   2. pre-order + transforms  parent's global is final before the child
//   3. post-order + bounds     children's boxes are final before the operator
//   4. influence + dirty rects the edge dilation, then old-union-new
//
// The ordering between 2 and 3 is not interchangeable and neither loop can be
// merged into the other: a bound needs a final global, and a global needs a
// final parent.
// ============================================================================
void CsgTree::rebuild(const entt::registry& registry, const CsgTreeContext& context) {
    m_context  = context;
    m_registry = &registry;

    m_nodes.clear();
    m_globals.clear();
    m_solid.clear();
    m_influence.clear();
    m_locals.clear();
    m_postOrder.clear();
    m_roots.clear();
    m_layerStack.clear();
    m_rejected.clear();
    m_byUuid.clear();
    m_dirtyRects.clear();

    // ------------------------------------------------------------------------
    // PASS 1a -- gather.
    //
    // Sorted by UUID before anything else is decided. entt's iteration order is
    // an implementation detail that changes when a component is added, when one
    // is removed and when a pool is compacted -- and two of the decisions below
    // (which of two claimants keeps a contested child, which of two duplicate
    // ids survives) are order-dependent. Sorting is what makes a scene load the
    // same way twice.
    // ------------------------------------------------------------------------
    std::unordered_map<uint64_t, entt::entity> entityByUuid;
    std::vector<uint64_t> ordered;

    {
        const auto view = registry.view<core::VoxelNodeComponent, core::UUIDComponent>();
        for (const entt::entity entity : view) {
            const uint64_t uuid = view.get<core::UUIDComponent>(entity).value;

            if (uuid == 0) {
                // Unreferenceable: a slot holds a UUID, and 0 is the empty slot.
                // Dropped rather than minted an id here, because this class does
                // not write to the registry.
                LOG_WARN("[CsgTree] A CSG node has no stable id and cannot take part in the tree.");
                continue;
            }
            if (!entityByUuid.emplace(uuid, entity).second) {
                LOG_WARN("[CsgTree] Duplicate node id {} — the later entity is ignored.", uuid);
                continue;
            }
            ordered.push_back(uuid);
        }
    }
    std::sort(ordered.begin(), ordered.end());

    // ------------------------------------------------------------------------
    // PASS 1b -- parentage, from the slots.
    //
    // EACH NODE HAS AT MOST ONE PARENT. A node appearing in two slots is only
    // reachable through a hand-edited scene (the editor's reparent command is a
    // move, not a link), and the first claimant in the sorted sweep keeps it.
    // ------------------------------------------------------------------------
    std::unordered_map<uint64_t, uint64_t> parentOfMap;
    std::unordered_map<uint64_t, int>      slotOfMap;

    for (const uint64_t uuid : ordered) {
        const entt::entity entity = entityByUuid[uuid];

        // An operator claims two slots; a PROCEDURAL LAYER claims one. Both go
        // through this loop rather than through two, because every rule below --
        // self-reference, a slot naming a deleted node, a node claimed twice --
        // applies identically to a layer's content edge. Splitting them would be
        // two copies of the same four checks, and the copy that got one wrong
        // would be the one nobody looks at.
        uint64_t operands[2] = { 0, 0 };
        int      slotCount   = 0;

        if (const auto* op = registry.try_get<core::VoxelOperatorComponent>(entity)) {
            operands[0] = op->operandA;
            operands[1] = op->operandB;
            slotCount   = 2;
        } else if (const auto* layer = registry.try_get<core::ProceduralLayerComponent>(entity)) {
            operands[0] = layer->content;
            slotCount   = 1;
        } else {
            continue;
        }

        for (int slot = 0; slot < slotCount; ++slot) {
            const uint64_t child = operands[slot];
            if (child == 0) continue;

            if (child == uuid) {
                LOG_WARN("[CsgTree] Node {} references itself in slot {} — the slot is treated as empty.",
                         uuid, slot == 0 ? "A" : "B");
                continue;
            }
            if (entityByUuid.find(child) == entityByUuid.end()) {
                // A slot pointing at a deleted node. Legal and inert: it
                // compiles exactly as an empty slot does.
                continue;
            }
            if (parentOfMap.find(child) != parentOfMap.end()) {
                LOG_WARN("[CsgTree] Node {} is claimed by two operators — the second claim is dropped.",
                         child);
                continue;
            }

            parentOfMap[child] = uuid;
            slotOfMap[child]   = slot;
        }
    }

    // Children by slot, so the pre-order walk can emit A before B without
    // re-reading the operator component.
    std::unordered_map<uint64_t, std::array<uint64_t, 2>> childrenOf;
    for (const auto& [child, parent] : parentOfMap) {
        auto& slots = childrenOf[parent];
        slots[static_cast<size_t>(slotOfMap[child])] = child;
    }

    // ------------------------------------------------------------------------
    // PASS 1c -- roots, in UUID order.
    //
    // BY UUID AND NOTHING ELSE, now that a root has no join and no authored
    // order. Roots are implicitly unioned and min is commutative and
    // associative, so their order does not change the field -- but it does
    // change the ORDER OF THE EMITTED OPS, and therefore the program hash the
    // evaluator dedupes on. A stable order is what lets two neighbouring chunks
    // recognise that they compiled the same program.
    //
    // The UUID is the right key for that because it survives a save/load and the
    // Play/Stop snapshot round trip, where an entt handle would not: `ordered`
    // is already sorted by it, so this sweep preserves that order for free.
    // ------------------------------------------------------------------------
    for (const uint64_t uuid : ordered) {
        if (parentOfMap.find(uuid) == parentOfMap.end()) m_roots.push_back(uuid);
    }

    // ------------------------------------------------------------------------
    // PASS 2 -- pre-order, and the transform cascade in the same sweep.
    //
    // An explicit stack rather than recursion. Not a micro-optimisation: this
    // data reaches here from a .scene file, which is user-editable text, and the
    // failure mode of an uncontained cycle is a stack overflow inside the tick.
    // The `visited` set is the containment -- a node reached twice is a back
    // edge, and it is dropped rather than followed.
    //
    // A pure cycle (A in B's slot, B in A's) is unreachable from any root by
    // construction, since neither node is a root, so it never enters this loop
    // at all and falls out below as "not reached". That is the same outcome the
    // design specifies -- the subtree compiles to EMPTY and logs -- arrived at
    // one step earlier.
    // ------------------------------------------------------------------------
    struct Pending {
        uint64_t uuid;
        uint64_t parent;
        int      slot;
        int      depth;
        bool     parentEnabled;
    };

    std::vector<Pending> stack;
    std::unordered_set<uint64_t> visited;

    stack.reserve(ordered.size());
    for (auto it = m_roots.rbegin(); it != m_roots.rend(); ++it) {
        stack.push_back(Pending{ *it, 0, -1, 0, true });
    }

    while (!stack.empty()) {
        const Pending pending = stack.back();
        stack.pop_back();

        if (!visited.insert(pending.uuid).second) {
            LOG_WARN("[CsgTree] Node {} is reachable twice — the second path is cut.", pending.uuid);
            continue;
        }
        if (pending.depth >= core::kMaxCsgDepth) {
            LOG_WARN("[CsgTree] Node {} is deeper than the {}-level cap and is dropped with its subtree.",
                     pending.uuid, core::kMaxCsgDepth);
            m_rejected.push_back(pending.uuid);
            continue;
        }

        const entt::entity entity = entityByUuid[pending.uuid];
        const auto& nodeComponent = registry.get<core::VoxelNodeComponent>(entity);

        CsgNode node;
        node.uuid      = pending.uuid;
        node.entity    = entity;
        node.parent    = pending.parent;
        node.slot      = pending.slot;
        node.enabled   = nodeComponent.enabled;
        node.depth     = pending.depth;

        // A muted ancestor mutes the whole subtree. Folded in here rather than
        // re-derived per query, because pre-order is exactly the order that
        // makes it a single AND.
        node.effectiveEnabled = pending.parentEnabled && nodeComponent.enabled;

        if (const auto* op = registry.try_get<core::VoxelOperatorComponent>(entity)) {
            node.isOperator  = true;
            node.op          = op->op;
            node.blendRadius = op->blendRadius;
            node.operandA    = op->operandA;
            node.operandB    = op->operandB;
        } else if (const auto* procedural = registry.try_get<core::ProceduralLayerComponent>(entity)) {
            // The layer's blend mode arrives through `op`, the same field an
            // operator's does. It IS the same thing -- how the thing beneath
            // meets the thing above -- and giving it a second name would mean
            // every consumer asking which kind of join it is holding before it
            // could read the mode.
            node.isProceduralLayer = true;
            node.op                = procedural->blendMode;
            node.blendRadius       = procedural->blendRadius;
            node.layerContent      = procedural->content;
            node.layerOrder        = procedural->layerOrder;
        } else if (const auto* substrate = registry.try_get<core::VoxelLayerComponent>(entity)) {
            node.isLayer = true;

            // WHICH KIND of substrate, decided here rather than by the compiler
            // asking the registry a second time. See CsgShapeSnapshot.
            node.isCanvasLayer = (substrate->source == core::VoxelLayerSource::Canvas);
        } else {
            core::VoxelPrimitiveKind kind = core::VoxelPrimitiveKind::Sphere;
            if (const auto* prim = registry.try_get<core::VoxelPrimitiveComponent>(entity)) {
                node.isPrimitive = true;
                kind = prim->kind;
            } else {
                node.isPrimitive = inferPrimitiveKind(registry, entity, kind);
            }
            node.kind = kind;

            // The shape's scalars, copied while the entity is in hand. This is
            // the LAST read of the registry for this node -- everything after it
            // works off the tree alone.
            if (node.isPrimitive) fillShapeSnapshot(registry, entity, kind, node.shape);
        }

        // HOW THIS NODE IS JOINED ONTO WHAT IS BENEATH IT: its parent's
        // operator. The distinction from node.op above is the difference between
        // the edge above this node and the edge below it, and conflating the two
        // is the classic slip.
        //
        // A ROOT KEEPS THE DEFAULT -- Union, zero fillet -- because that is now
        // literally how roots are joined. It is not dead storage: joinOp is what
        // csgInfluenceDilation() reads to decide how far past its solid box a
        // node can still change the result, and a hard Union's reach is the
        // quantisation band alone.
        if (pending.parent != 0) {
            const entt::entity parentEntity = entityByUuid[pending.parent];

            if (const auto* parentOp = registry.try_get<core::VoxelOperatorComponent>(parentEntity)) {
                node.joinOp          = parentOp->op;
                node.joinBlendRadius = parentOp->blendRadius;
            } else if (const auto* parentLayer =
                           registry.try_get<core::ProceduralLayerComponent>(parentEntity)) {
                // A layer is a PASS-THROUGH: its content is not joined to a
                // sibling, it is joined to the whole world beneath the layer. So
                // the content's edge is the layer's blend, which is what decides
                // how far past its solid box it can still change the result.
                node.joinOp          = parentLayer->blendMode;
                node.joinBlendRadius = parentLayer->blendRadius;
            }
        } else if (node.isProceduralLayer) {
            // A layer root joins the substrate by its own blend mode. Not the
            // default Union: a Subtract layer's reach past its solid box is the
            // fillet, and under-stating it is the one error the bounds algebra
            // forbids.
            node.joinOp          = node.op;
            node.joinBlendRadius = node.blendRadius;
        }

        // --- the cascade, for this node --------------------------------------
        core::transform local;
        if (const auto* xf = registry.try_get<core::transform>(entity)) local = *xf;

        // A layer has no transform at all: freezing collapses the transform into
        // the data, and the layer's grid is aligned to the world's so the leaf
        // reads this thread's own voxel from a co-located page. Allowing one
        // would turn a single coalesced load into a trilinear gather across up
        // to eight pages. See design.md §11.5.
        if (node.isLayer) local = core::transform{};

        if (node.isOperator) node.scaleWasClamped = uniformiseOperatorScale(local);

        const Affine3x4 localAffine = affineFromTransform(local);

        ResolvedTransform resolved;
        if (pending.parent == 0) {
            resolved.objectToWorld = localAffine;
        } else {
            // The parent's index is strictly less than this one's, because this
            // IS pre-order -- which is the whole reason pass 2 is a sweep and
            // not a recursion with a memoisation table.
            const uint32_t parentIndex = m_byUuid[pending.parent];
            resolved.objectToWorld = affineCompose(m_globals[parentIndex].objectToWorld, localAffine);
        }

        bool singular = false;
        resolved.worldToObject = affineInverse(resolved.objectToWorld, &singular);
        resolved.singular      = singular;
        resolved.lipschitz     = affineLipschitz(resolved.objectToWorld);
        resolved.maxScale      = affineMaxScale(resolved.objectToWorld);

        const uint32_t index = static_cast<uint32_t>(m_nodes.size());
        m_byUuid[node.uuid] = index;
        m_nodes.push_back(node);
        m_globals.push_back(resolved);
        m_locals.push_back(localAffine);

        // Slot B first so that slot A comes off the stack first: the Outliner
        // reads A above B, and a post-order derived from this ordering is the
        // emission order the compiler will want.
        if (node.isOperator || node.isProceduralLayer) {
            const auto found = childrenOf.find(node.uuid);
            if (found != childrenOf.end()) {
                for (int slot = 1; slot >= 0; --slot) {
                    const uint64_t child = found->second[static_cast<size_t>(slot)];
                    if (child != 0) {
                        stack.push_back(Pending{ child, node.uuid, slot,
                                                 pending.depth + 1, node.effectiveEnabled });
                    }
                }
            }
        }
    }

    // Anything with a VoxelNodeComponent that no root reaches. Today that is
    // exactly the cycle case; it is reported rather than silently absent so the
    // Outliner can show the rows as orphaned instead of losing them.
    for (const uint64_t uuid : ordered) {
        if (visited.find(uuid) == visited.end()) {
            m_rejected.push_back(uuid);
            LOG_WARN("[CsgTree] Node {} is unreachable from any root — a cycle in the slots. "
                     "It compiles to EMPTY.", uuid);
        }
    }

    m_solid.assign(m_nodes.size(), WorldBounds{});
    m_influence.assign(m_nodes.size(), WorldBounds{});

    // Post-order is pre-order reversed for the *bounds* purpose: reversing a
    // pre-order guarantees every child precedes its parent, which is the only
    // property pass 3 needs. It is not the canonical left-right post-order the
    // emitter will want, so it is built explicitly rather than assumed.
    m_postOrder.resize(m_nodes.size());
    for (size_t i = 0; i < m_nodes.size(); ++i) {
        m_postOrder[i] = static_cast<uint32_t>(m_nodes.size() - 1 - i);
    }

    // ------------------------------------------------------------------------
    // PASS 3 -- bounds, bottom-up.
    // ------------------------------------------------------------------------
    for (const uint32_t index : m_postOrder) {
        const CsgNode& node = m_nodes[index];

        if (!node.effectiveEnabled) {
            // A muted node compiles to EMPTY, and the operator algebra carries
            // that upward on its own: Union(EMPTY,B) is B, Subtract(EMPTY,B) is
            // EMPTY, Intersect(EMPTY,B) is EMPTY. No second table is needed for
            // muting, which is the point of expressing it as a bound.
            m_solid[index] = WorldBounds{};
            continue;
        }

        if (node.isOperator) {
            WorldBounds a, b;
            if (node.operandA != 0) {
                const uint32_t childIndex = indexOf(node.operandA);
                if (childIndex != kNoIndex) a = m_solid[childIndex];
            }
            if (node.operandB != 0) {
                const uint32_t childIndex = indexOf(node.operandB);
                if (childIndex != kNoIndex) b = m_solid[childIndex];
            }
            m_solid[index] = operatorSolidBounds(node.op, a, b, m_context.bandMetres, node.blendRadius);
            continue;
        }

        if (node.isProceduralLayer) {
            // A PASS-THROUGH. The layer bounds exactly what its content bounds,
            // because the layer adds no geometry of its own -- it only says how
            // that geometry meets the world. Its blend mode is accounted for one
            // level up, in the influence dilation (see joinOp above), which is
            // where every other edge's reach is accounted for too.
            //
            // An empty layer bounds to nothing, which prunes it out of every
            // chunk. That is right: a layer with no content writes nothing.
            m_solid[index] = WorldBounds{};
            if (node.layerContent != 0) {
                const uint32_t childIndex = indexOf(node.layerContent);
                if (childIndex != kNoIndex) m_solid[index] = m_solid[childIndex];
            }
            continue;
        }

        if (node.isLayer) {
            const auto& layer = registry.get<core::VoxelLayerComponent>(node.entity);

            // The canvas is a heightfield: everything below its surface is
            // solid, so its box is the world's. A frozen layer's box is the box
            // of its occupied chunks, which does not exist until something has
            // been frozen -- empty until then, which prunes it out of every
            // chunk and is exactly right for a layer with no pages.
            m_solid[index] = (layer.source == core::VoxelLayerSource::Canvas)
                           ? m_context.canvasBounds
                           : WorldBounds{};
            continue;
        }

        if (!node.isPrimitive || m_globals[index].singular) {
            // A node with no shape, or one whose transform collapsed an axis to
            // zero. Empty is correct for both: there is nothing to bound.
            m_solid[index] = WorldBounds{};
            continue;
        }

        const Affine3x4& toWorld = m_globals[index].objectToWorld;
        const float      band    = m_context.bandMetres;

        switch (node.kind) {
        case core::VoxelPrimitiveKind::Sphere:
            // A cave carries the same fields under a different component; it
            // bounds identically, which is the whole reason the two collapse
            // into one primitive under a tree.
            if (const auto* sphere = registry.try_get<core::VoxelSphereComponent>(node.entity)) {
                m_solid[index] = sphereSolidBounds(*sphere, toWorld, band);
            } else if (const auto* cave = registry.try_get<core::VoxelCaveComponent>(node.entity)) {
                core::VoxelSphereComponent asSphere;
                asSphere.radius       = cave->radius;
                asSphere.centreOffset = cave->centreOffset;
                m_solid[index] = sphereSolidBounds(asSphere, toWorld, band);
            }
            break;

        case core::VoxelPrimitiveKind::Rock:
            if (const auto* rock = registry.try_get<core::VoxelRockComponent>(node.entity)) {
                m_solid[index] = rockSolidBounds(*rock, toWorld, band);
            }
            break;

        case core::VoxelPrimitiveKind::Box:
            if (const auto* box = registry.try_get<core::VoxelBoxComponent>(node.entity)) {
                m_solid[index] = boxSolidBounds(*box, toWorld, band);
            }
            break;

        case core::VoxelPrimitiveKind::Cylinder:
            if (const auto* cylinder = registry.try_get<core::VoxelCylinderComponent>(node.entity)) {
                m_solid[index] = cylinderSolidBounds(*cylinder, toWorld, band);
            }
            break;

        case core::VoxelPrimitiveKind::Capsule:
            if (const auto* capsule = registry.try_get<core::VoxelCapsuleComponent>(node.entity)) {
                m_solid[index] = capsuleSolidBounds(*capsule, toWorld, band);
            }
            break;

        case core::VoxelPrimitiveKind::Count:
        default:
            // Unreachable through toVoxelPrimitiveKind(), which clamps. Left
            // empty rather than asserted: a hand-edited kind index has already
            // been folded to Sphere by the time it reaches a component.
            break;
        }
    }

    // ------------------------------------------------------------------------
    // PASS 3b -- the composition order.
    //
    // Built here rather than in pass 1c because it needs the resolved nodes: a
    // root's KIND decides which band of the stack it lands in, and that is not
    // known until the components have been read.
    //
    // Three bands, and the middle one is the interesting case:
    //
    //   substrate     VoxelLayerComponent -- canvas, frozen. The bottom by
    //                 construction; no blend mode, no order, nothing to sort
    //                 against.
    //   procedural    a ProceduralLayerComponent wrapper, at its layerOrder.
    //   bare          a root that is neither: a primitive or operator somebody
    //                 unparented, or a scene from before layers existed. Folded
    //                 as an implicit Union layer at order 0 rather than dropped,
    //                 because dropping it would make "drag a node to the root"
    //                 delete it from the world with no message.
    // ------------------------------------------------------------------------
    // Whether the tree owns the terrain. Over EVERY node rather than the roots,
    // because a canvas dropped into an operator's slot -- Subtract(Sphere,
    // Canvas), which is the whole reason the canvas became an entity -- still
    // means the expression samples the heightfield and the base field must not
    // be seeded underneath it.
    m_hasCanvasLayer = false;
    for (size_t i = 0; i < m_nodes.size(); ++i) {
        if (!m_nodes[i].isLayer || !m_nodes[i].effectiveEnabled) continue;

        const auto* layer = registry.try_get<core::VoxelLayerComponent>(m_nodes[i].entity);
        if (layer && layer->source == core::VoxelLayerSource::Canvas) {
            m_hasCanvasLayer = true;
            break;
        }
    }

    m_layerStack = m_roots;

    std::stable_sort(m_layerStack.begin(), m_layerStack.end(),
                     [this](uint64_t a, uint64_t b) {
                         const CsgNode* na = find(a);
                         const CsgNode* nb = find(b);
                         if (!na || !nb) return false;

                         const auto band = [](const CsgNode& node) {
                             if (node.isLayer)           return 0;   // substrate
                             if (node.isProceduralLayer) return 1;
                             return 1;                               // bare, folded as Union
                         };

                         const int ba = band(*na), bb = band(*nb);
                         if (ba != bb) return ba < bb;

                         // Within the procedural band, the authored order. A bare
                         // root has layerOrder 0, which is the default a fresh
                         // layer gets -- so unwrapped nodes interleave with
                         // wrapped ones the way the user would expect rather than
                         // all sinking to one end.
                         if (na->layerOrder != nb->layerOrder) return na->layerOrder < nb->layerOrder;
                         return na->uuid < nb->uuid;
                     });

    // ------------------------------------------------------------------------
    // PASS 4 -- influence boxes, then the dirty rects.
    // ------------------------------------------------------------------------
    for (size_t i = 0; i < m_nodes.size(); ++i) {
        const CsgNode& node = m_nodes[i];
        const float dilation = csgInfluenceDilation(node.joinOp, m_context.bandMetres,
                                                    node.joinBlendRadius);
        m_influence[i] = boundsDilate(m_solid[i], dilation);
    }

    std::unordered_map<uint64_t, PreviousState> current;
    current.reserve(m_nodes.size());

    bool changed = false;

    for (size_t i = 0; i < m_nodes.size(); ++i) {
        const CsgNode& node = m_nodes[i];

        PreviousState state;
        state.influence = m_influence[i];
        state.signature = structureSignature(node);

        const auto found = m_previous.find(node.uuid);
        if (found == m_previous.end()) {
            // New to the tree. Everywhere it can reach is new work; there is no
            // old box to union with.
            if (!state.influence.isEmpty()) m_dirtyRects.push_back(state.influence);
            changed = true;
        } else if (!boundsEqual(found->second.influence, state.influence)
                   || found->second.signature != state.signature) {
            // Moved, reshaped, or restructured. The union of where it WAS and
            // where it IS -- which is what repaints the negative space a moved
            // subtractive operand leaves behind, and the reason this is keyed on
            // the node rather than on whose bounds changed.
            const WorldBounds hull = boundsHull(found->second.influence, state.influence);
            if (!hull.isEmpty()) m_dirtyRects.push_back(hull);
            changed = true;
        }

        current.emplace(node.uuid, state);
    }

    // Deleted, muted into nothing, or dropped as unreachable. Its old box is
    // still holding density that nothing will write over otherwise.
    for (const auto& [uuid, state] : m_previous) {
        if (current.find(uuid) != current.end()) continue;

        if (!state.influence.isEmpty()) m_dirtyRects.push_back(state.influence);
        changed = true;
    }

    m_previous = std::move(current);
    if (changed) ++m_version;
}

uint64_t CsgTree::structureSignature(const CsgNode& node) {
    // Everything that changes the WORLD without necessarily moving a box.
    //
    // The case this exists for: Union(A,B) edited to Subtract(A,B) with B
    // entirely inside A. Every bound in the tree is unchanged -- the union's
    // hull and the subtract's A operand are the same box -- and yet the world
    // now has a hole in it. Keying invalidation on bounds alone would repaint
    // nothing.
    uint64_t hash = 1469598103934665603ull;
    mix(hash, node.parent);
    mix(hash, static_cast<uint64_t>(node.slot + 1));
    mix(hash, static_cast<uint64_t>(node.op));
    mix(hash, floatBits(node.blendRadius));
    mix(hash, static_cast<uint64_t>(node.joinOp));
    mix(hash, floatBits(node.joinBlendRadius));
    mix(hash, static_cast<uint64_t>(node.kind));
    mix(hash, node.effectiveEnabled ? 1ull : 0ull);
    mix(hash, node.operandA);
    mix(hash, node.operandB);

    // The layer edge, for the same reason as the operator edge above: moving a
    // layer's stack position, or swapping its content, changes the world without
    // necessarily moving any box in the tree.
    mix(hash, node.layerContent);
    mix(hash, static_cast<uint64_t>(static_cast<int64_t>(node.layerOrder)));
    return hash;
}

// ============================================================================
// TOPOLOGY QUERIES
// ============================================================================
uint32_t CsgTree::indexOf(uint64_t uuid) const {
    const auto found = m_byUuid.find(uuid);
    return (found == m_byUuid.end()) ? kNoIndex : found->second;
}

const CsgNode* CsgTree::find(uint64_t uuid) const {
    const uint32_t index = indexOf(uuid);
    return (index == kNoIndex) ? nullptr : &m_nodes[index];
}

uint64_t CsgTree::parentOf(uint64_t uuid) const {
    const CsgNode* node = find(uuid);
    return node ? node->parent : 0;
}

std::vector<uint64_t> CsgTree::subtree(uint64_t uuid) const {
    std::vector<uint64_t> out;

    const uint32_t start = indexOf(uuid);
    if (start == kNoIndex) return out;

    // Pre-order puts a subtree in one contiguous run: every descendant follows
    // its root and precedes the next node at or above the root's depth. So the
    // whole subtree is a scan forward to the first node that is not deeper,
    // with no set and no second traversal.
    const int rootDepth = m_nodes[start].depth;
    out.push_back(uuid);

    for (size_t i = start + 1; i < m_nodes.size(); ++i) {
        if (m_nodes[i].depth <= rootDepth) break;
        out.push_back(m_nodes[i].uuid);
    }
    return out;
}

int CsgTree::subtreeHeight(uint64_t uuid) const {
    const uint32_t start = indexOf(uuid);
    if (start == kNoIndex) return 0;

    const int rootDepth = m_nodes[start].depth;
    int deepest = rootDepth;

    for (size_t i = start + 1; i < m_nodes.size(); ++i) {
        if (m_nodes[i].depth <= rootDepth) break;
        deepest = std::max(deepest, m_nodes[i].depth);
    }
    return deepest - rootDepth;
}

bool CsgTree::canParent(uint64_t child, uint64_t parent) const {
    if (child == 0) return false;
    if (indexOf(child) == kNoIndex) return false;

    // Unparenting is always legal: a root cannot be inside anything.
    if (parent == 0) return true;
    if (parent == child) return false;
    if (indexOf(parent) == kNoIndex) return false;

    // Only an operator or a procedural layer has slots to drop into.
    const CsgNode* parentNode = find(parent);
    if (!parentNode || !(parentNode->isOperator || parentNode->isProceduralLayer)) return false;

    // Walk up from the prospective parent. Reaching `child` means the drop
    // would put a node inside its own subtree. O(depth), which is cheap enough
    // for the Outliner to call per candidate row per frame -- so an illegal drop
    // is a disabled row during the drag rather than a rejection on release.
    for (uint64_t walk = parent; walk != 0; walk = parentOf(walk)) {
        if (walk == child) return false;
    }

    // ...and the result has to fit under the depth cap, below which the
    // interpreter's stack budget is provable.
    return parentNode->depth + 1 + subtreeHeight(child) < core::kMaxCsgDepth;
}

// ============================================================================
// RESOLVED STATE
// ============================================================================
const ResolvedTransform* CsgTree::globalTransform(uint64_t uuid) const {
    const uint32_t index = indexOf(uuid);
    return (index == kNoIndex) ? nullptr : &m_globals[index];
}

WorldBounds CsgTree::solidBounds(uint64_t uuid) const {
    const uint32_t index = indexOf(uuid);
    return (index == kNoIndex) ? WorldBounds{} : m_solid[index];
}

WorldBounds CsgTree::influenceBounds(uint64_t uuid) const {
    const uint32_t index = indexOf(uuid);
    return (index == kNoIndex) ? WorldBounds{} : m_influence[index];
}

// ============================================================================
// INVALIDATION
// ============================================================================
WorldBounds CsgTree::dirtyWorldBox() const {
    WorldBounds hull;
    for (const WorldBounds& rect : m_dirtyRects) hull = boundsHull(hull, rect);
    return hull;
}

uint32_t CsgTree::collectCoveredChunks(const SvoWorldConfig& config,
                                       std::vector<ChunkRef>& outChunks) const {
    const size_t before = outChunks.size();

    // Over the LAYER STACK, not over every node: a layer's influence box is its
    // content's box dilated by its own blend reach, so the union is identical
    // and the number of rects to collect from is the number of layers rather
    // than the number of nodes.
    //
    // A muted layer contributes nothing -- effectiveEnabled folds to an empty
    // solid box in pass 3, which dilates to an empty influence box here -- so
    // hiding a branch gives its chunks back rather than pinning them resident.
    for (const uint64_t uuid : m_layerStack) {
        const uint32_t index = indexOf(uuid);
        if (index == kNoIndex) continue;

        // ================================================================
        // THE SUBSTRATE IS EXCLUDED, AND IT HAS TO BE.
        //
        // The canvas is a heightfield, so its bounds are the WORLD -- 327,680
        // macro-chunks against a 32,768-page pool. Counting it as coverage
        // would mark every chunk in the world as "something writes here",
        // which makes this loop enumerate the entire grid and makes the
        // reclamation pass that reads it never release anything again. The
        // pool would fill and stay full.
        //
        // It is also the wrong question. Coverage exists to answer "did an
        // AUTHORED edit put geometry here, in a chunk that might otherwise
        // look empty" -- which is what shapes in open air need and what the
        // streamer cannot infer. Where the terrain is resident is the
        // streamer's own decision, made from the camera, and it was never
        // this function's to make.
        // ================================================================
        if (m_nodes[index].isLayer) continue;

        if (m_influence[index].isEmpty()) continue;

        collectOverlappedChunks(config, m_influence[index], outChunks);
    }

    std::sort(outChunks.begin() + static_cast<ptrdiff_t>(before), outChunks.end(),
              [](const ChunkRef& a, const ChunkRef& b) { return a.macroIdx < b.macroIdx; });
    outChunks.erase(std::unique(outChunks.begin() + static_cast<ptrdiff_t>(before), outChunks.end(),
                                [](const ChunkRef& a, const ChunkRef& b) {
                                    return a.macroIdx == b.macroIdx;
                                }),
                    outChunks.end());

    return static_cast<uint32_t>(outChunks.size() - before);
}

uint32_t CsgTree::collectDirtyChunks(const SvoWorldConfig& config,
                                     std::vector<ChunkRef>& outChunks) const {
    const size_t before = outChunks.size();

    // Per rect rather than over the hull, deliberately. Two edits at opposite
    // corners of the world have a hull covering everything between them, and
    // collecting from that would rewrite the whole world for two moved pebbles.
    for (const WorldBounds& rect : m_dirtyRects) {
        collectOverlappedChunks(config, rect, outChunks);
    }

    // Overlapping rects produce duplicate chunks, and a duplicate is not merely
    // wasted work: the chunk list drives several kernels in a row, and the mip
    // pass would filter the same page twice.
    std::sort(outChunks.begin() + static_cast<ptrdiff_t>(before), outChunks.end(),
              [](const ChunkRef& a, const ChunkRef& b) { return a.macroIdx < b.macroIdx; });
    outChunks.erase(std::unique(outChunks.begin() + static_cast<ptrdiff_t>(before), outChunks.end(),
                                [](const ChunkRef& a, const ChunkRef& b) {
                                    return a.macroIdx == b.macroIdx;
                                }),
                    outChunks.end());

    return static_cast<uint32_t>(outChunks.size() - before);
}

// ============================================================================
// R8 -- THE STALE-GLOBAL CHECK
//
// What it actually catches, stated precisely so it is not mistaken for a
// tautology: pass 2 composes each global from the parent's ALREADY-WRITTEN
// entry, which is only valid because m_nodes is in pre-order. This recomputes
// the same product by walking UP the parent chain and composing outward-in --
// a different traversal over the same operands, in the same associativity. If
// the pre-order invariant is ever broken (a child emitted before its parent, a
// parent index pointing at the wrong entry) the sweep reads a stale or
// uninitialised global and the two disagree.
//
// A stale global is otherwise unfindable from outside: the bounds are derived
// from the same stale matrix, so the world is self-consistently wrong and
// nothing fires.
// ============================================================================
bool CsgTree::verifyTransformsFromScratch() const {
    for (size_t i = 0; i < m_nodes.size(); ++i) {
        // The chain from this node up to its root, root-last.
        std::vector<uint32_t> chain;
        for (uint64_t walk = m_nodes[i].uuid; walk != 0; ) {
            const uint32_t index = indexOf(walk);
            if (index == kNoIndex) return false;

            chain.push_back(index);
            walk = m_nodes[index].parent;

            if (chain.size() > m_nodes.size()) return false;  // a cycle got through
        }

        Affine3x4 composed;
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            composed = affineCompose(composed, m_locals[*it]);
        }

        for (int element = 0; element < 12; ++element) {
            const float expected = m_globals[i].objectToWorld.m[element];
            const float actual   = composed.m[element];

            // A tolerance rather than equality, in case a future pass reorders
            // the composition: the two are the same product and float
            // multiplication is not associative, so equal-to-the-bit is a
            // stronger claim than this check needs to make.
            if (!(std::fabs(expected - actual) <= 1e-4f * (1.0f + std::fabs(expected)))) {
                return false;
            }
        }
    }
    return true;
}

} // namespace compute::svo
