#pragma once

#include "compute/svo/csgBounds.h"
#include "compute/svo/rockModifier.h"
#include "scene/sceneComponents.h"

#include <entt/entt.hpp>

#include <algorithm>
#include <memory>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace compute::svo {
    struct ResolvedTransform {
        Affine3x4 objectToWorld;

        Affine3x4 worldToObject;

        float lipschitz = 1.0f;

        float maxScale = 1.0f;

        bool singular = false;
    };

    struct CsgShapeSnapshot {
        float centre[3] = { 0.0f, 0.0f, 0.0f };

        float extents[3] = { 0.0f, 0.0f, 0.0f };

        float radius       = 0.0f;
        float height       = 0.0f;
        float upperRadius  = 0.0f; // second radius of a frustum or tube radius of a torus
        float cornerRadius = 0.0f;

        float    ridgeAmplitude = 0.0f;
        float    noiseFrequency = 0.0f;
        float    warpStrength   = 0.0f;
        uint32_t octaves        = 1;
        uint32_t seed           = 0;

        bool valid = false;
    };

    class MeshField;
    class SplineSweep;
    struct SplineSlice;

    struct CsgNode {
        std::shared_ptr<const MeshField> mesh;
        float meshDistance(DirectX::XMFLOAT3 p) const;
        bool usableMask() const {
            return effectiveEnabled && !profileOnly &&
                   (shape.valid || (kind!=core::VoxelPrimitiveKind::Spline && kind!=core::VoxelPrimitiveKind::Mesh));
        }
        bool profileOnly = false;
        uint64_t sweepKey = 0, sliceKey = 0;
        std::shared_ptr<const SplineSweep> sweep;
        std::shared_ptr<const SplineSlice> slice;
        float splineDistance(DirectX::XMFLOAT3 p) const;
        float sweepBand = 0;

        uint64_t     uuid   = 0;
        entt::entity entity = entt::null;

        uint64_t parent = 0;

        int slot = -1;

        bool isGroup = false;
        bool isOperator  = false;

        bool isLayer     = false;

        bool isPrimitive = false;

        bool isProceduralLayer = false;

        core::VoxelPrimitiveKind kind = core::VoxelPrimitiveKind::Sphere;

        CsgShapeSnapshot shape{};

        bool isCanvasLayer = false;

        core::VoxelBlendMode op = core::VoxelBlendMode::Union;
        float                blendRadius = 0.0f;

        uint64_t operandA = 0;
        uint64_t operandB = 0;

        uint64_t layerContent = 0;
        int32_t  layerOrder   = 0;

        bool enabled = true;

        bool effectiveEnabled = true;

        core::VoxelBlendMode joinOp = core::VoxelBlendMode::Union;
        float                joinBlendRadius = 0.0f;

        int depth = 0;

        bool scaleWasClamped = false;
    };

    struct CsgTreeContext {
        float bandMetres = 0.0f;

        WorldBounds canvasBounds;
    };

    CsgTreeContext csgContextFromSettings(const core::GlobalVoxelSettings& settings);

    class CsgTree {
    public:
        void rebuild(const entt::registry& registry, const CsgTreeContext& context);

        uint64_t version() const { return m_version; }

        const CsgTreeContext& context() const { return m_context; }

        const entt::registry* registry() const { return m_registry; }

        // Detached expressions retain resolved transforms and shared immutable
        // mesh/sweep payloads without borrowing a scene on the worker thread.
        void detachRegistry() { m_registry = nullptr; }

        size_t nodeCount() const { return m_nodes.size(); }

        const std::vector<CsgNode>& nodes() const { return m_nodes; }

        const std::vector<uint32_t>& postOrder() const { return m_postOrder; }

        const std::vector<uint64_t>& roots() const { return m_roots; }

        const std::vector<uint64_t>& layerStack() const { return m_layerStack; }

        // A root intersection masks the entire preceding stack. Its presence
        // and order have global impact, while moving its shape remains local.
        uint64_t stackMaskSignature() const { return m_stackMaskSignature; }

        // A mask outside the query still clears the input. All other
        // operations are identity beyond the conservative influence hull.
        bool mayAffect(const WorldBounds& query) const {
            return m_stackMaskSignature || boundsOverlap(m_stackBounds, query);
        }

        // For private bake samplers only. Keep the resolved world transforms,
        // nested operands and original order of the selected root expressions.
        void selectBakeRoots(const std::vector<uint64_t>& roots) {
            m_layerStack.erase(std::remove_if(m_layerStack.begin(),m_layerStack.end(),[&](uint64_t id) {
                return std::find(roots.begin(), roots.end(), id)==roots.end();
            }),m_layerStack.end());
        }

        bool hasCanvasLayer() const { return m_hasCanvasLayer; }

        uint32_t indexOf(uint64_t uuid) const;

        const CsgNode* find(uint64_t uuid) const;

        uint64_t parentOf(uint64_t uuid) const;

        std::vector<uint64_t> subtree(uint64_t uuid) const;

        uint64_t subtreeSignature(uint64_t uuid) const;

        bool canParent(uint64_t child, uint64_t parent) const;

        int subtreeHeight(uint64_t uuid) const;

        const ResolvedTransform* globalTransform(uint64_t uuid) const;

        WorldBounds solidBounds(uint64_t uuid) const;

        // Can this node put matter anywhere, as the tree COMPOSES it?
        //
        // False for a cutter: a node consumed as the B operand of a Subtract or a
        // SmoothSubtract only ever removes, however solid its own bounds are.
        // operatorSolidBounds() already knows this -- a Subtract's solid bounds are
        // operand A's alone -- but a reader that walks the LEAF primitives instead of the
        // composed bounds loses it, and then a subtract sphere reads as "a shape reaches
        // here" in empty air. Walks consumers upward, so a cutter nested under further
        // operators is still a cutter.
        bool addsMatter(uint64_t uuid) const;

        WorldBounds influenceBounds(uint64_t uuid) const;

        const std::vector<WorldBounds>& dirtyRects() const { return m_dirtyRects; }

        WorldBounds dirtyWorldBox() const;

        WorldBounds worldBounds() const;

        uint32_t collectDirtyChunks(const SvoWorldConfig& config,
                                    std::vector<ChunkRef>& outChunks) const;

        void clearDirty() { m_dirtyRects.clear(); }

        void markRegionDirty(const WorldBounds& region) {
            if (!region.isEmpty()) m_dirtyRects.push_back(region);
        }

        uint32_t collectCoveredChunks(const SvoWorldConfig& config,
                                      std::vector<ChunkRef>& outChunks) const;

        const std::vector<uint64_t>& rejected() const { return m_rejected; }

        bool verifyTransformsFromScratch() const;

    private:
        uint64_t nodeSignature(size_t index) const;
        uint64_t computeStackMaskSignature() const;
        uint64_t m_stackMaskSignature = 0;
        WorldBounds m_stackBounds;

        std::vector<CsgNode>                     m_nodes;
        std::vector<ResolvedTransform>           m_globals;
        std::vector<WorldBounds>                 m_solid;
        std::vector<WorldBounds>                 m_influence;
        std::vector<uint32_t>                    m_postOrder;
        std::vector<uint64_t>                    m_roots;

        std::vector<uint64_t>                    m_layerStack;
        std::vector<uint64_t>                    m_rejected;
        std::unordered_map<uint64_t, uint32_t>   m_byUuid;

        std::vector<Affine3x4> m_locals;

        struct PreviousState {
            WorldBounds influence;
            uint64_t    signature = 0;
            uint64_t sweepKey = 0, sliceKey = 0;
            std::shared_ptr<const SplineSweep> sweep;
            std::shared_ptr<const SplineSlice> slice;
            std::shared_ptr<const MeshField> mesh;
        };
        std::unordered_map<uint64_t, PreviousState> m_previous;

        std::vector<WorldBounds> m_dirtyRects;

        const entt::registry* m_registry = nullptr;

        CsgTreeContext m_context;
        uint64_t       m_version = 0;

        bool m_hasCanvasLayer = false;
    };

}
