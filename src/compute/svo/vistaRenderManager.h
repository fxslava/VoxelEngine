#pragma once

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/meshResolution.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/virtualGeometryFrame.h"

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

namespace compute::render {
    enum class VistaRenderMode : uint8_t {
        // Drill to the most detailed representation the screen asks for. A sub-node the
        // cache does not hold is not covered by drawing its parent -- that overlaps the
        // siblings that did arrive -- it is COMMANDED as a plug meshed at the sub-node's
        // own extent from the nearest coarse data, and counted as a hole until it lands.
        MaxDetailWithFallback = 0,

        // Split only where the whole subtree can be covered from what is resident right
        // now. A group with one missing sibling draws as a group. No overlaps, no holes,
        // and the detail arrives a frame later than it could have.
        SeamlessResidency = 1,
    };

    // One entry of the pre-cache vista list: a unit of a cascade, named before anything is
    // asked of the geometry cache. This list is the traversal's domain -- the render
    // manager never walks the cache's records, it walks these and asks the cache about
    // them, which is what makes "what is drawn" a function of the vista rather than of
    // whatever happens to be resident.
    struct VistaNode {
        svo::PageKey key      = svo::kInvalidPageKey;
        uint32_t     macroIdx = 0;
        uint32_t     lod      = 0;
        uint32_t     unitIdx  = 0;
        float        distSq   = 0.0f;
    };

    // Mode A's output: a unit the traversal wanted, the cache does not hold, and the
    // cascade a plug for it can be meshed from. `sourceLod == SVO_MAX_LODS` means there is
    // nothing coarser to mesh from either, which is a hole nothing can currently fill.
    struct VistaPlugRequest {
        svo::PageKey key       = svo::kInvalidPageKey;
        uint32_t     macroIdx  = 0;
        uint32_t     lod       = 0;
        uint32_t     unitIdx   = 0;
        uint32_t     sourceLod = svo::SVO_MAX_LODS;
    };

    struct VistaRenderStats {
        uint32_t roots     = 0;
        uint32_t visited   = 0;
        uint32_t emitted   = 0;
        uint32_t descents  = 0;

        // Mode B: a split the traversal wanted and refused because the subtree was not
        // wholly resident. The measure of how much detail seamlessness is costing.
        uint32_t heldCoarse = 0;

        // Mode A: plugs commanded this build.
        uint32_t plugs = 0;

        // A unit with no run of its own, no plug source, and no coarser cover.
        uint32_t holes = 0;

        uint32_t culledEmpty = 0;

        // Units the mesher has already measured as holding no geometry. Distinct from
        // culledEmpty, which is the AST's answer before anything was baked, and from
        // holes, which are units nobody has an answer for yet.
        uint32_t meshedEmpty = 0;

        // Descents refused by the depth bound rather than by residency. A walk that is not
        // bounded turns one far coarse root into 8^depth visits.
        uint32_t depthCapped = 0;

        uint32_t emittedAtLod[svo::SVO_MAX_LODS] = {};

        uint64_t drawnVertices = 0;
    };

    struct VistaRenderConfig {
        // How many cascades below a root the walk may descend in one build.
        uint32_t maxDescentDepth = 4;
    };

    class VistaRenderManager {
    public:
        // Conservative non-empty oracle over a UNIT, not a chunk. If anything below this
        // unit holds geometry it MUST answer true: the traversal takes a false as
        // permission to stop, and a wrong false is a hole it never comes back for. An
        // oracle over a box that contains the unit's children satisfies this by
        // containment, which is what the AST-hull test the vista uses already is.
        using UnitOccupancyFn = std::function<bool(uint32_t lod, uint32_t unitIdx)>;

        // "The mesher ran here and produced nothing", which is NOT the same answer as "the
        // cache does not hold this". The first is covered -- air is drawn by drawing
        // nothing -- and the second is a hole. Without this the traversal plugs empty sky
        // forever: the plug meshes to nothing, the unit is still missing, and it asks
        // again on the next frame.
        using KnownEmptyFn = std::function<bool(uint32_t lod, uint32_t unitIdx)>;

        struct View {
            float camVoxX = 0.0f, camVoxY = 0.0f, camVoxZ = 0.0f;

            const float* lodMinDist = nullptr;
            const float* lodMaxDist = nullptr;
        };

        void configure(uint32_t gridX, uint32_t gridY, uint32_t gridZ,
                       const VistaRenderConfig& config = {});

        bool isReady() const { return m_gridX != 0 && m_gridY != 0 && m_gridZ != 0; }

        void setMode(VistaRenderMode mode) { m_mode = mode; }
        VistaRenderMode mode() const { return m_mode; }

        void setOccupancy(UnitOccupancyFn fn) { m_occupied = std::move(fn); }

        void setKnownEmpty(KnownEmptyFn fn) { m_knownEmpty = std::move(fn); }

        void setConfig(const VistaRenderConfig& config) { m_config = config; }
        const VistaRenderConfig& config() const { return m_config; }

        // `vistaNeeded` is VistaManager::needed() -- the shells, verbatim, before the cache
        // has been asked anything about them.
        void build(const std::vector<svo::NeededChunk>& vistaNeeded,
                   const MeshResolution& cache, const View& view);

        void clear();

        const std::vector<VistaNode>& list() const { return m_list; }

        const std::vector<VistaPlugRequest>& plugs() const { return m_plugs; }

        const std::vector<MeshDrawItem>& drawList(uint32_t lod) const { return m_draw[lod]; }

        const VistaRenderStats& stats() const { return m_stats; }

        // Exposed for the tests and for the frame's own accounting: the unit a chunk sits
        // in at a cascade, and the anchor chunk a unit's mesh run is filed under.
        uint32_t anchorMacroOf(uint32_t lod, uint32_t unitIdx) const;

    private:
        struct Unit {
            uint32_t lod     = 0;
            uint32_t unitIdx = 0;
        };

        uint32_t desiredLodFor(uint32_t lod, uint32_t unitIdx, const View& view) const;

        MeshRun runFor(uint32_t lod, uint32_t unitIdx, const MeshResolution& cache) const;

        bool occupied(uint32_t lod, uint32_t unitIdx) const;

        bool meshedEmpty(uint32_t lod, uint32_t unitIdx) const;

        uint32_t childrenOf(uint32_t lod, uint32_t unitIdx, Unit* out) const;

        bool subtreeResident(uint32_t lod, uint32_t unitIdx, const MeshResolution& cache,
                             uint32_t depthLeft);

        void visit(uint32_t lod, uint32_t unitIdx, uint32_t depthLeft,
                   const MeshResolution& cache, const View& view);

        void emit(uint32_t lod, const MeshRun& run);

        void miss(uint32_t lod, uint32_t unitIdx, const MeshResolution& cache);

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;

        VistaRenderConfig m_config;
        VistaRenderMode   m_mode = VistaRenderMode::SeamlessResidency;

        UnitOccupancyFn m_occupied;
        KnownEmptyFn    m_knownEmpty;

        std::vector<VistaNode>        m_list;
        std::vector<VistaPlugRequest> m_plugs;

        std::vector<MeshDrawItem> m_draw[svo::SVO_MAX_LODS];

        VistaRenderStats m_stats;

        // (lod << 32) | unitIdx -> resolvable. One build's worth; the recursion revisits
        // the same subtree once per sibling without it.
        std::unordered_map<uint64_t, uint8_t> m_resolvable;
    };

}
