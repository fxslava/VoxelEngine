#include "compute/svo/csgTree.h"
#include "compute/svo/primitiveDistance.h"
#include "compute/svo/csgCompiler.h"
#include "compute/svo/splineField.h"
#include "compute/svo/meshField.h"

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

    void fillShapeSnapshot(const entt::registry& registry, entt::entity entity,
                           core::VoxelPrimitiveKind kind, CsgShapeSnapshot& out) {
        switch (kind) {
        case core::VoxelPrimitiveKind::Sphere:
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

        case core::VoxelPrimitiveKind::Cone:
        case core::VoxelPrimitiveKind::TruncatedCone:
            if (const auto* cone = registry.try_get<core::VoxelConeComponent>(entity)) {
                out.radius = cone->lowerRadius;
                out.upperRadius = cone->upperRadius;
                out.height = cone->height;
                out.centre[0] = cone->centreOffset.x;
                out.centre[1] = cone->centreOffset.y;
                out.centre[2] = cone->centreOffset.z;
                out.valid = true;
            }
            return;

        case core::VoxelPrimitiveKind::Torus:
            if (const auto* torus = registry.try_get<core::VoxelTorusComponent>(entity)) {
                out.radius = torus->majorRadius;
                out.upperRadius = torus->minorRadius;
                out.centre[0] = torus->centreOffset.x;
                out.centre[1] = torus->centreOffset.y;
                out.centre[2] = torus->centreOffset.z;
                out.valid = true;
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

    bool boundsEqual(const WorldBounds& a, const WorldBounds& b) {
        if (a.isEmpty() || b.isEmpty()) return a.isEmpty() && b.isEmpty();

        return a.min.x == b.min.x && a.min.y == b.min.y && a.min.z == b.min.z
            && a.max.x == b.max.x && a.max.y == b.max.y && a.max.z == b.max.z;
    }

    inline void mix(uint64_t& hash, uint64_t value) {
        hash ^= value + 0x9E3779B97F4A7C15ull + (hash << 6) + (hash >> 2);
    }

    inline uint64_t floatBits(float value) {
        uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(value), "float is not 32 bits");
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }

    uint64_t pathSignature(const core::VoxelSplineComponent& path) {
        uint64_t key=1469598103934665603ull;
        mix(key,path.smooth); mix(key,path.closed); mix(key,uint32_t(path.profile));
        for (auto v:{path.cornerRadius,path.topRatio,path.thickness,path.rotation,
                     path.scale.x,path.scale.y,path.offset.x,path.offset.y}) mix(key,floatBits(v));
        for (auto& p:path.points)
            for (float v:{p.position.x,p.position.y,p.position.z,p.tangent.x,p.tangent.y,p.tangent.z,
                          p.width,p.height,p.radius,p.roll}) mix(key,floatBits(v));
        return key;
    }

    // Interpret the same ordered postfix expression as the volume kernels.
    // Reuse the picking oracle, including rock displacement and hierarchy scale.
    float sectionDistance(const CsgTree& tree,const CsgProgram& program,XMFLOAT3 p) {
        float stack[kCsgMaxStack]{};
        unsigned sp=0;
        for (unsigned i=0;i<program.header.opCount;++i) {
            const auto code=program.ops[i], op=code&255, arg=code>>8;
            if (op<CSG_OP_BINARY_BASE) {
                if (op==CSG_OP_PUSH_EMPTY) { stack[sp++]=kCsgFarAway; continue; }
                const auto& node=tree.nodes()[program.leaves[arg]._pad];
                stack[sp++]=primitiveDistance(node,*tree.globalTransform(node.uuid),p);
            } else {
                const float b=stack[--sp], a=stack[sp-1], k=program.kTable[arg];
                const auto smoothMin=[k](float x,float y) {
                    const float h=std::max(0.f,k-std::abs(x-y));
                    return std::min(x,y)-(k>0 ? h*h/(4*k) : 0);
                };
                stack[sp-1]=op==CSG_OP_INTERSECT ? std::max(a,b)
                           : op==CSG_OP_SUBTRACT || op==CSG_OP_SMOOTH_SUBTRACT ?
                             -smoothMin(-a,b) : smoothMin(a,b);
            }
        }
        return sp ? stack[0] : kCsgFarAway;
    }

    std::shared_ptr<const SplineSlice> sampleSection(const CsgTree& tree,
            const core::VoxelSplineComponent& path,const CsgProgram& program) {
        core::transform plane;
        plane.position=path.sliceOrigin;
        plane.rotation={XMConvertToRadians(path.sliceRotation.x),XMConvertToRadians(path.sliceRotation.y),
                        XMConvertToRadians(path.sliceRotation.z)};
        auto frame=affineCompose(tree.globalTransform(path.profileUuid)->objectToWorld,affineFromTransform(plane));
        auto box=mapBox(affineInverse(frame),tree.solidBounds(path.profileUuid));
        if (box.isEmpty()) return {};
        const float span=1.02f*std::max({.001f,std::abs(box.min.x),std::abs(box.min.y),
                                             std::abs(box.max.x),std::abs(box.max.y)});
        auto result=std::make_shared<SplineSlice>();
        const float inv=1.f/(span*affineLipschitz(frame));
        for (unsigned y=0;y<SplineSlice::dim;++y) for (unsigned x=0;x<SplineSlice::dim;++x) {
            auto p=affineTransformPoint(frame,{(x/128.f-1)*span,(y/128.f-1)*span,0});
            result->values[y*SplineSlice::dim+x]=sectionDistance(tree,program,p)*inv;
        }
        return result;
    }

    bool inferPrimitiveKind(const entt::registry& registry, entt::entity entity,
                            core::VoxelPrimitiveKind& outKind) {
        if (registry.all_of<core::VoxelMeshComponent>(entity)) {
            outKind = core::VoxelPrimitiveKind::Mesh; return true;
        }
        if (registry.all_of<core::VoxelSplineComponent>(entity)) {
            outKind = core::VoxelPrimitiveKind::Spline; return true;
        }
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
        if (const auto* cone = registry.try_get<core::VoxelConeComponent>(entity)) {
            outKind = cone->upperRadius && cone->lowerRadius
                ? core::VoxelPrimitiveKind::TruncatedCone : core::VoxelPrimitiveKind::Cone;
            return true;
        }
        if (registry.all_of<core::VoxelTorusComponent>(entity)) {
            outKind = core::VoxelPrimitiveKind::Torus; return true;
        }
        if (registry.all_of<core::VoxelCapsuleComponent>(entity)) {
            outKind = core::VoxelPrimitiveKind::Capsule;  return true;
        }

        if (registry.all_of<core::VoxelCaveComponent>(entity)) {
            outKind = core::VoxelPrimitiveKind::Sphere;   return true;
        }
        return false;
    }

    bool uniformiseOperatorScale(core::transform& xf) {
        const float sx = std::fabs(xf.scale.x);
        const float sy = std::fabs(xf.scale.y);
        const float sz = std::fabs(xf.scale.z);

        if (sx == sy && sy == sz) return false;

        const float uniform = std::max({ sx, sy, sz });
        xf.scale = { uniform, uniform, uniform };
        return true;
    }

}

float CsgNode::meshDistance(XMFLOAT3 p) const {
    return mesh ? mesh->distance(p) : kCsgFarAway;
}

float CsgNode::splineDistance(XMFLOAT3 p) const {
    return sweep ? sweep->sdf(p,1e9f,[this](float x,float y) {
        return slice ? slice->sample(x,y) : kCsgFarAway;
    }) : kCsgFarAway;
}

CsgTreeContext csgContextFromSettings(const core::GlobalVoxelSettings& settings) {
    CsgTreeContext context;

    const float spanX = settings.worldMax.x - settings.worldMin.x;
    const uint32_t voxelsX = settings.gridX * 32u;

    if (spanX > 0.0f && voxelsX != 0) {
        context.bandMetres = kDensityBandVoxels * (spanX / static_cast<float>(voxelsX));
    }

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

    std::unordered_map<uint64_t, entt::entity> entityByUuid;
    std::vector<uint64_t> ordered;

    {
        const auto view = registry.view<core::VoxelNodeComponent, core::UUIDComponent>();
        for (const entt::entity entity : view) {
            const uint64_t uuid = view.get<core::UUIDComponent>(entity).value;

            if (uuid == 0) {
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

    std::unordered_map<uint64_t, uint64_t> parentOfMap;
    std::unordered_map<uint64_t, int>      slotOfMap;

    for (const uint64_t uuid : ordered) {
        const entt::entity entity = entityByUuid[uuid];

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

    std::unordered_map<uint64_t, std::array<uint64_t, 2>> childrenOf;
    for (const auto& [child, parent] : parentOfMap) {
        auto& slots = childrenOf[parent];
        slots[static_cast<size_t>(slotOfMap[child])] = child;
    }

    for (const uint64_t uuid : ordered) {
        if (parentOfMap.find(uuid) == parentOfMap.end()) m_roots.push_back(uuid);
    }

    // Groups own transforms and visibility only. Keep the expressions in
    // stack order even when their Outliner parents are different.
    std::unordered_map<uint64_t, std::vector<uint64_t>> members;
    for (auto id : ordered) {
        const auto& c = registry.get<core::VoxelNodeComponent>(entityByUuid.at(id));
        if (c.group && (parentOfMap.count(id) || registry.any_of<core::VoxelPrimitiveComponent,
                core::VoxelOperatorComponent,core::ProceduralLayerComponent,core::VoxelLayerComponent>(entityByUuid.at(id)))) {
            m_rejected.push_back(id);
            continue;
        }
        if (!c.parentGroup) continue;
        auto found = entityByUuid.find(c.parentGroup);
        if (parentOfMap.count(id) || found==entityByUuid.end() ||
            !registry.get<core::VoxelNodeComponent>(found->second).group) {
            m_rejected.push_back(id);
            continue;
        }
        members[c.parentGroup].push_back(id);
        parentOfMap[id] = c.parentGroup;
    }
    m_roots.erase(std::remove_if(m_roots.begin(),m_roots.end(),[&](auto id){return parentOfMap.count(id)!=0;}),m_roots.end());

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
        node.profileOnly = nodeComponent.profileOnly || (pending.parent && find(pending.parent)->profileOnly);
        node.isGroup   = nodeComponent.group;
        node.depth     = pending.depth;

        node.effectiveEnabled = pending.parentEnabled && nodeComponent.enabled;

        if (const auto* op = registry.try_get<core::VoxelOperatorComponent>(entity)) {
            node.isOperator  = true;
            node.op          = op->op;
            node.blendRadius = op->blendRadius;
            node.operandA    = op->operandA;
            node.operandB    = op->operandB;
        } else if (const auto* procedural = registry.try_get<core::ProceduralLayerComponent>(entity)) {
            node.isProceduralLayer = true;
            node.op                = procedural->blendMode;
            node.blendRadius       = procedural->blendRadius;
            node.layerContent      = procedural->content;
            node.layerOrder        = procedural->layerOrder;
        } else if (const auto* substrate = registry.try_get<core::VoxelLayerComponent>(entity)) {
            node.isLayer = true;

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

            if (node.isPrimitive) fillShapeSnapshot(registry, entity, kind, node.shape);
        }

        if (pending.parent != 0 && !registry.get<core::VoxelNodeComponent>(entityByUuid.at(pending.parent)).group) {
            const entt::entity parentEntity = entityByUuid[pending.parent];

            if (const auto* parentOp = registry.try_get<core::VoxelOperatorComponent>(parentEntity)) {
                node.joinOp          = parentOp->op;
                node.joinBlendRadius = parentOp->blendRadius;
            } else if (const auto* parentLayer =
                           registry.try_get<core::ProceduralLayerComponent>(parentEntity)) {
                node.joinOp          = parentLayer->blendMode;
                node.joinBlendRadius = parentLayer->blendRadius;
            }
        } else if (node.isProceduralLayer) {
            node.joinOp          = node.op;
            node.joinBlendRadius = node.blendRadius;
        }

        core::transform local;
        if (const auto* xf = registry.try_get<core::transform>(entity)) local = *xf;

        if (node.isLayer) local = core::transform{};

        if (node.isOperator) node.scaleWasClamped = uniformiseOperatorScale(local);

        const Affine3x4 localAffine = affineFromTransform(local);

        ResolvedTransform resolved;
        if (pending.parent == 0) {
            resolved.objectToWorld = localAffine;
        } else {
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

        if (node.isGroup) {
            const auto& children = members[node.uuid];
            for (auto it=children.rbegin(); it!=children.rend(); ++it)
                stack.push_back({*it,node.uuid,-1,pending.depth+1,node.effectiveEnabled});
        } else if (node.isOperator || node.isProceduralLayer) {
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

    for (const uint64_t uuid : ordered) {
        if (visited.find(uuid) == visited.end()) {
            m_rejected.push_back(uuid);
            LOG_WARN("[CsgTree] Node {} is unreachable from any root — a cycle in the slots. "
                     "It compiles to EMPTY.", uuid);
        }
    }

    m_solid.assign(m_nodes.size(), WorldBounds{});
    m_influence.assign(m_nodes.size(), WorldBounds{});

    m_postOrder.resize(m_nodes.size());
    for (size_t i = 0; i < m_nodes.size(); ++i) {
        m_postOrder[i] = static_cast<uint32_t>(m_nodes.size() - 1 - i);
    }

    for (const uint32_t index : m_postOrder) {
        CsgNode& node = m_nodes[index];

        if (!node.effectiveEnabled) {
            m_solid[index] = WorldBounds{};
            continue;
        }

        if (node.isGroup) {
            for (auto id:members[node.uuid]) m_solid[index]=boundsHull(m_solid[index],solidBounds(id));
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
            m_solid[index] = WorldBounds{};
            if (node.layerContent != 0) {
                const uint32_t childIndex = indexOf(node.layerContent);
                if (childIndex != kNoIndex) m_solid[index] = m_solid[childIndex];
            }
            continue;
        }

        if (node.isLayer) {
            const auto& layer = registry.get<core::VoxelLayerComponent>(node.entity);

            m_solid[index] = (layer.source == core::VoxelLayerSource::Canvas)
                           ? m_context.canvasBounds
                           : WorldBounds{};
            continue;
        }

        if (!node.isPrimitive || m_globals[index].singular) {
            m_solid[index] = WorldBounds{};
            continue;
        }

        const Affine3x4& toWorld = m_globals[index].objectToWorld;
        const float      band    = m_context.bandMetres;

        switch (node.kind) {
        case core::VoxelPrimitiveKind::Mesh:
            if (const auto* binding=registry.try_get<core::VoxelMeshComponent>(node.entity))
                node.mesh=MeshField::acquire(binding->mesh);
            if (node.mesh) {
                node.shape.valid=true;
                float reach=band;
                for (auto* n=&node; n; n=n->parent ? &m_nodes[indexOf(n->parent)] : nullptr)
                    reach+=csgInfluenceDilation(n->joinOp,band,n->joinBlendRadius);
                // Expand before transforming. Nonuniform scales and sheared
                // parent frames use the conservative local distance metric.
                const WorldBounds box{node.mesh->minimum(),node.mesh->maximum()};
                m_solid[index]=mapBox(toWorld,boundsDilate(box,reach/m_globals[index].lipschitz));
            }
            break;
        case core::VoxelPrimitiveKind::Spline:
            if (auto* path=registry.try_get<core::VoxelSplineComponent>(node.entity)) {
                const auto it=m_previous.find(node.uuid);
                auto old=it==m_previous.end() ? nullptr : it->second.sweep;
                node.sweepKey=pathSignature(*path);
                node.sweep=old && it->second.sweepKey==node.sweepKey ? old :
                    std::make_shared<SplineSweep>(*path,1.42f,old.get());
                float reach=band;
                for (auto* n=&node; n; n=n->parent ? &m_nodes[indexOf(n->parent)] : nullptr)
                    reach+=csgInfluenceDilation(n->joinOp,band,n->joinBlendRadius);
                node.sweepBand=std::max(.0001f,reach/m_globals[index].lipschitz);
                node.shape.valid=!node.sweep->bounds().isEmpty();
                m_solid[index]=mapBox(toWorld,boundsDilate(node.sweep->bounds(),node.sweepBand));
            }
            break;
        case core::VoxelPrimitiveKind::Sphere:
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

        case core::VoxelPrimitiveKind::Cone:
        case core::VoxelPrimitiveKind::TruncatedCone:
            if (const auto* cone = registry.try_get<core::VoxelConeComponent>(node.entity))
                m_solid[index] = coneSolidBounds(*cone, toWorld, band);
            break;

        case core::VoxelPrimitiveKind::Torus:
            if (const auto* torus = registry.try_get<core::VoxelTorusComponent>(node.entity))
                m_solid[index] = torusSolidBounds(*torus, toWorld, band);
            break;

        case core::VoxelPrimitiveKind::Capsule:
            if (const auto* capsule = registry.try_get<core::VoxelCapsuleComponent>(node.entity)) {
                m_solid[index] = capsuleSolidBounds(*capsule, toWorld, band);
            }
            break;

        case core::VoxelPrimitiveKind::Count:
        default:
            break;
        }
    }

    m_hasCanvasLayer = false;
    for (size_t i = 0; i < m_nodes.size(); ++i) {
        if (!m_nodes[i].isLayer || !m_nodes[i].effectiveEnabled) continue;

        const auto* layer = registry.try_get<core::VoxelLayerComponent>(m_nodes[i].entity);
        if (layer && layer->source == core::VoxelLayerSource::Canvas) {
            m_hasCanvasLayer = true;
            break;
        }
    }

    for (const auto& n : m_nodes)
        if (!n.isGroup && (!n.parent || find(n.parent)->isGroup)) m_layerStack.push_back(n.uuid);

    std::stable_sort(m_layerStack.begin(), m_layerStack.end(),
                     [this](uint64_t a, uint64_t b) {
                         const CsgNode* na = find(a);
                         const CsgNode* nb = find(b);
                         if (!na || !nb) return false;

                         const auto band = [](const CsgNode& node) {
                             if (node.isLayer)           return 0;
                             if (node.isProceduralLayer) return 1;
                             return 1;
                         };

                         const int ba = band(*na), bb = band(*nb);
                         if (ba != bb) return ba < bb;

                         if (na->layerOrder != nb->layerOrder) return na->layerOrder < nb->layerOrder;
                         return na->uuid < nb->uuid;
                     });

    for (size_t i = 0; i < m_nodes.size(); ++i) {
        const CsgNode& node = m_nodes[i];
        const float dilation = csgInfluenceDilation(node.joinOp, m_context.bandMetres,
                                                    node.joinBlendRadius);
        m_influence[i] = boundsDilate(m_solid[i], dilation);
    }

    // Resolve slices only after all global transforms and bounds exist. A
    // profile may contain ordinary expressions and groups, never a sweep
    // or a terrain layer, so reference cycles cannot enter the evaluator.
    for (auto& node:m_nodes) {
        if (!node.sweep) continue;
        const auto& path=registry.get<core::VoxelSplineComponent>(node.entity);
        if (path.profile!=core::SplineProfile::Custom) continue;
        const auto root=path.profileUuid;
        const auto* source=find(root);
        bool valid=source && source->effectiveEnabled && !globalTransform(root)->singular;
        auto ids=subtree(root);
        for (auto id:ids) {
            auto* child=find(id);
            if (child->isLayer || child->kind==core::VoxelPrimitiveKind::Spline) valid=false;
        }
        if (valid) {
            node.sliceKey=subtreeSignature(root);
            for (float v:{path.sliceOrigin.x,path.sliceOrigin.y,path.sliceOrigin.z,
                          path.sliceRotation.x,path.sliceRotation.y,path.sliceRotation.z})
                mix(node.sliceKey,floatBits(v));
            auto old=m_previous.find(node.uuid);
            if (old!=m_previous.end() && node.sliceKey==old->second.sliceKey) node.slice=old->second.slice;
            else {
                auto profile=*this;
                for (auto id:ids) profile.m_nodes[indexOf(id)].profileOnly=false;
                profile.selectBakeRoots(ids);
                auto build=compileCsgProgram(profile,solidBounds(root),source->isGroup ? 0 : root);
                if (!build.overflowed && !build.isBaseOnly && build.program.header.opCount)
                    node.slice=sampleSection(profile,path,build.program);
            }
        }
        if (!node.slice) node.shape.valid=false;
    }
    m_layerStack.erase(std::remove_if(m_layerStack.begin(),m_layerStack.end(),[this](uint64_t id){ return find(id)->profileOnly; }),m_layerStack.end());
    for (size_t i=0;i<m_nodes.size();++i)
        if (m_nodes[i].profileOnly) m_influence[i]={};

    std::unordered_map<uint64_t, PreviousState> current;
    current.reserve(m_nodes.size());

    bool changed = false;

    for (size_t i = 0; i < m_nodes.size(); ++i) {
        const CsgNode& node = m_nodes[i];

        PreviousState state;
        state.influence = node.isGroup ? WorldBounds{} : m_influence[i];
        state.signature = nodeSignature(i);
        state.sweepKey=node.sweepKey;
        state.sliceKey=node.sliceKey;
        state.mesh=node.mesh;
        state.sweep=node.sweep;
        state.slice=node.slice;

        const auto found = m_previous.find(node.uuid);
        if (found == m_previous.end()) {
            if (!state.influence.isEmpty()) m_dirtyRects.push_back(state.influence);
            changed = true;
        } else if (node.sweep && found->second.sweep && found->second.signature==state.signature
                   && found->second.sweepKey!=state.sweepKey) {
            if (!node.profileOnly)
                for (auto box:node.sweep->changedBounds(*found->second.sweep))
                    m_dirtyRects.push_back(mapBox(m_globals[i].objectToWorld,boundsDilate(box,node.sweepBand)));
            changed=true;
        } else if ((!node.isOperator && !node.isProceduralLayer && !boundsEqual(found->second.influence, state.influence))
                   || found->second.signature != state.signature) {
            const WorldBounds hull = boundsHull(found->second.influence, state.influence);
            if (!hull.isEmpty()) m_dirtyRects.push_back(hull);
            changed = true;
        }

        current.emplace(node.uuid, state);
    }

    for (const auto& [uuid, state] : m_previous) {
        if (current.find(uuid) != current.end()) continue;

        if (!state.influence.isEmpty()) m_dirtyRects.push_back(state.influence);
        changed = true;
    }

    m_stackMaskSignature = computeStackMaskSignature();
    m_stackBounds = worldBounds();
    m_previous = std::move(current);
    if (changed) ++m_version;
}

uint64_t CsgTree::computeStackMaskSignature() const {
    uint64_t hash = 0;
    for (const auto uuid : m_layerStack) {
        const auto* layer = find(uuid);
        if (!layer || !layer->isProceduralLayer || layer->op != core::VoxelBlendMode::Intersect)
            continue;
        const auto* operand = find(layer->layerContent);
        if (!operand || !operand->usableMask()) continue;
        if (!hash) hash = 1469598103934665603ull;
        mix(hash, uuid);
        mix(hash, static_cast<uint64_t>(static_cast<int64_t>(layer->layerOrder)));
    }
    return hash;
}

uint64_t CsgTree::nodeSignature(size_t index) const {
    const auto& node = m_nodes[index];
    uint64_t hash = 1469598103934665603ull;
    mix(hash, node.parent);
    mix(hash, node.profileOnly);
    if (node.mesh) mix(hash,node.mesh->key());
    mix(hash,node.sliceKey);
    mix(hash,floatBits(node.sweepBand));
    mix(hash, static_cast<uint64_t>(node.slot + 1));
    mix(hash, static_cast<uint64_t>(node.op));
    mix(hash, floatBits(node.blendRadius));
    mix(hash, static_cast<uint64_t>(node.joinOp));
    mix(hash, floatBits(node.joinBlendRadius));
    mix(hash, static_cast<uint64_t>(node.kind));
    mix(hash, node.effectiveEnabled ? 1ull : 0ull);
    mix(hash, node.operandA);
    mix(hash, node.operandB);

    mix(hash, node.layerContent);
    mix(hash, static_cast<uint64_t>(static_cast<int64_t>(node.layerOrder)));

    // Rounding a box, reseeding a rock and mirroring a rotated primitive
    // can all change the field while preserving its exact world AABB.
    if (node.isPrimitive) {
        const auto& s = node.shape;
        mix(hash, s.valid);
        for (float v : s.centre) mix(hash, floatBits(v));
        for (float v : s.extents) mix(hash, floatBits(v));
        for (float v : {s.radius, s.upperRadius, s.height, s.cornerRadius, s.ridgeAmplitude,
                        s.noiseFrequency, s.warpStrength}) mix(hash, floatBits(v));
        mix(hash, s.octaves);
        mix(hash, s.seed);
        for (float v : m_globals[index].objectToWorld.m) mix(hash, floatBits(v));
    }
    return hash;
}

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

    const int rootDepth = m_nodes[start].depth;
    out.push_back(uuid);

    for (size_t i = start + 1; i < m_nodes.size(); ++i) {
        if (m_nodes[i].depth <= rootDepth) break;
        out.push_back(m_nodes[i].uuid);
    }
    return out;
}

uint64_t CsgTree::subtreeSignature(uint64_t uuid) const {
    const uint32_t start = indexOf(uuid);
    if (start == kNoIndex) return 0;

    uint64_t hash = 1469598103934665603ull;
    mix(hash, uuid);

    const int rootDepth = m_nodes[start].depth;

    for (size_t i = start; i < m_nodes.size(); ++i) {
        if (i > start && m_nodes[i].depth <= rootDepth) break;

        mix(hash, m_nodes[i].uuid);
        mix(hash, nodeSignature(i));
        mix(hash,m_nodes[i].sweepKey);

        if (i < m_influence.size()) {
            const WorldBounds& influence = m_influence[i];
            mix(hash, floatBits(influence.min.x));
            mix(hash, floatBits(influence.min.y));
            mix(hash, floatBits(influence.min.z));
            mix(hash, floatBits(influence.max.x));
            mix(hash, floatBits(influence.max.y));
            mix(hash, floatBits(influence.max.z));
        }
    }

    return hash == 0 ? 1ull : hash;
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

    if (parent == 0) return true;
    if (parent == child) return false;
    if (indexOf(parent) == kNoIndex) return false;

    const CsgNode* parentNode = find(parent);
    if (!parentNode || !(parentNode->isGroup || parentNode->isOperator || parentNode->isProceduralLayer)) return false;
    const auto* moving = find(child);
    if (moving->isGroup && !parentNode->isGroup) return false;
    if (parentNode->isGroup && moving->parent && !find(moving->parent)->isGroup) return false;

    for (uint64_t walk = parent; walk != 0; walk = parentOf(walk)) {
        if (walk == child) return false;
    }

    return parentNode->depth + 1 + subtreeHeight(child) < core::kMaxCsgDepth;
}

const ResolvedTransform* CsgTree::globalTransform(uint64_t uuid) const {
    const uint32_t index = indexOf(uuid);
    return (index == kNoIndex) ? nullptr : &m_globals[index];
}

WorldBounds CsgTree::solidBounds(uint64_t uuid) const {
    const uint32_t index = indexOf(uuid);
    return (index == kNoIndex) ? WorldBounds{} : m_solid[index];
}

bool CsgTree::addsMatter(uint64_t uuid) const {
    if (uuid == 0) return true;

    const auto removesItsSecondOperand = [](core::VoxelBlendMode op) {
        return op == core::VoxelBlendMode::Subtract
            || op == core::VoxelBlendMode::SmoothSubtract;
    };

    // Walk consumers. The bound is the node count: every step moves strictly up a
    // finite DAG, and a cycle in an authored tree must not hang a diagnostic.
    uint64_t current = uuid;
    for (size_t guard = 0; guard <= m_nodes.size(); ++guard) {
        if (indexOf(current) == kNoIndex) return true;

        uint64_t consumer = 0;
        bool     asSubtrahend = false;

        for (const CsgNode& node : m_nodes) {
            if (node.isOperator) {
                if (node.operandB == current) {
                    consumer     = node.uuid;
                    asSubtrahend = removesItsSecondOperand(node.op);
                    break;
                }
                if (node.operandA == current) { consumer = node.uuid; break; }
                continue;
            }

            // A layer passes its content through unchanged; how the LAYER joins the stack
            // is then the layer's own question, asked on the next turn of this walk.
            if (node.layerContent == current) { consumer = node.uuid; break; }
        }

        if (asSubtrahend) return false;

        // Nothing consumes it: an unparented node is still composited, so it is a root
        // and it adds. Its own op still decides how it joins the stack.
        if (consumer == 0) break;

        current = consumer;
    }

    const CsgNode* node = find(current);
    if (!node) return true;

    // A procedural layer carries the op it joins the stack with. A layer that subtracts
    // cannot add matter either, however solid the shapes inside it are.
    if (node->isProceduralLayer && removesItsSecondOperand(node->op)) return false;

    return true;
}

WorldBounds CsgTree::influenceBounds(uint64_t uuid) const {
    const uint32_t index = indexOf(uuid);
    return (index == kNoIndex) ? WorldBounds{} : m_influence[index];
}

WorldBounds CsgTree::worldBounds() const {
    WorldBounds hull;

    for (const WorldBounds& influence : m_influence) {
        if (!influence.isEmpty()) hull = boundsHull(hull, influence);
    }

    // A canvas substrate is terrain, not a shape: it reaches wherever the canvas does,
    // and the tree's own node bounds say nothing about it.
    if (m_hasCanvasLayer && !m_context.canvasBounds.isEmpty()) {
        hull = boundsHull(hull, m_context.canvasBounds);
    }

    return hull;
}

WorldBounds CsgTree::dirtyWorldBox() const {
    WorldBounds hull;
    for (const WorldBounds& rect : m_dirtyRects) hull = boundsHull(hull, rect);
    return hull;
}

uint32_t CsgTree::collectCoveredChunks(const SvoWorldConfig& config,
                                       std::vector<ChunkRef>& outChunks) const {
    const size_t before = outChunks.size();

    for (const uint64_t uuid : m_layerStack) {
        const uint32_t index = indexOf(uuid);
        if (index == kNoIndex) continue;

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

    for (const WorldBounds& rect : m_dirtyRects) {
        collectOverlappedChunks(config, rect, outChunks);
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

bool CsgTree::verifyTransformsFromScratch() const {
    for (size_t i = 0; i < m_nodes.size(); ++i) {
        std::vector<uint32_t> chain;
        for (uint64_t walk = m_nodes[i].uuid; walk != 0; ) {
            const uint32_t index = indexOf(walk);
            if (index == kNoIndex) return false;

            chain.push_back(index);
            walk = m_nodes[index].parent;

            if (chain.size() > m_nodes.size()) return false;
        }

        Affine3x4 composed;
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            composed = affineCompose(composed, m_locals[*it]);
        }

        for (int element = 0; element < 12; ++element) {
            const float expected = m_globals[i].objectToWorld.m[element];
            const float actual   = composed.m[element];

            if (!(std::fabs(expected - actual) <= 1e-4f * (1.0f + std::fabs(expected)))) {
                return false;
            }
        }
    }
    return true;
}

}
