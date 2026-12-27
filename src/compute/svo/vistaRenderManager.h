#pragma once

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/meshResolution.h"
#include "compute/svo/svoManager.h"
#include "compute/svo/virtualGeometryFrame.h"

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <unordered_set>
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

    // One unit the traversal wanted and could not draw, with the reason decomposed.
    // The three questions a hole has to answer are separable and this separates them:
    // whether the cache has a record at all, whether that record names a run at this
    // cascade, and whether the pool still holds the run the record names. A hole with
    // `storedRun` set and `resolved` clear is a resolveRun() failure -- the record
    // survived its geometry.
    struct VistaHole {
        svo::PageKey key      = svo::kInvalidPageKey;
        uint32_t     macroIdx = UINT32_MAX;
        uint32_t     lod      = 0;
        uint32_t     unitIdx  = 0;

        bool recordFound    = false;
        bool recordResident = false;
        bool storedRun      = false;
        bool resolved       = false;

        // The cascade a plug could be meshed from, or SVO_MAX_LODS when nothing coarser
        // is resident either. Filled in both modes; only Mode A acts on it.
        uint32_t sourceLod = svo::SVO_MAX_LODS;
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

        // What the occupancy oracle cost this build, aggregated rather than sampled. The
        // traversal asks it once per visited unit and again per child of every held-coarse
        // node, so it is called thousands of times a frame -- far too often for one
        // profiler scope each, and far too expensive to leave unmeasured. Counted here so
        // the heartbeat can say whether a slow build is the WALK or the ORACLE.
        uint32_t occupancyCalls  = 0;
        uint64_t occupancyMicros = 0;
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
            uint32_t minimumLod = 0; // camera coverage floor under mesh pressure
            // A non-null set restricts refinement to the camera's selected
            // family paths. Keys use the same LOD0 anchors as the Vista roots.
            const std::unordered_set<svo::PageKey>* feedbackSplits = nullptr;
            bool retainCover = false;
        };

        void buildCover(const std::vector<svo::NeededChunk>& leaves, const MeshResolution& cache,
                        std::unordered_set<svo::PageKey>& selected,
                        const std::function<bool(svo::PageKey,svo::PageKey)>& canReplace = {});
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

        const std::vector<svo::PageKey>& drawKeys() const { return m_drawKeys; }

        const std::vector<VistaNode>& list() const { return m_list; }

        // A ready sibling is a dependency of the same split as a missing
        // sibling. Protection ends when the traversal stops asking for it.
        const std::vector<svo::PageKey>& dependencies() const { return m_dependencies; }

        const std::vector<VistaPlugRequest>& plugs() const { return m_plugs; }

        // Every hole this build found, in both modes, capped at kMaxRecordedHoles so a
        // cold frame cannot turn the diagnostic into the cost. `stats().holes` is the
        // true count and is never capped.
        const std::vector<VistaHole>& holes() const { return m_holes; }

        // The two oracles, asked from outside. An audit has to be able to say whether the
        // AST claimed this unit was solid and whether the mesher had already measured it
        // empty, and both answers live behind these callbacks.
        bool isOccupied(uint32_t lod, uint32_t unitIdx) const { return occupied(lod, unitIdx); }
        bool isMeshedEmpty(uint32_t lod, uint32_t unitIdx) const {
            return meshedEmpty(lod, unitIdx);
        }

        const std::vector<MeshDrawItem>& drawList(uint32_t lod) const { return m_draw[lod]; }

        const VistaRenderStats& stats() const { return m_stats; }

        // Exposed for the tests and for the frame's own accounting: the unit a chunk sits
        // in at a cascade, and the anchor chunk a unit's mesh run is filed under.
        uint32_t anchorMacroOf(uint32_t lod, uint32_t unitIdx) const;

    private:
        std::vector<svo::PageKey> m_drawKeys;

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

        // GENERATION, not display. Pushed whenever a unit the screen wants is not in the
        // cache -- whether the traversal then draws a coarser ancestor over it or leaves a
        // hole is a separate question, answered by the mode.
        void requestPlug(uint32_t lod, uint32_t unitIdx, uint32_t sourceLod);

        // The children a held-coarse node did not descend into. Seamless mode covers them
        // by drawing their parent, which is a display decision; without this they were
        // never asked for either, and the detail could not arrive to make the split
        // possible on a later frame.
        void requestMissingChildren(uint32_t lod, uint32_t unitIdx, const MeshResolution& cache);

        uint32_t m_gridX = 0, m_gridY = 0, m_gridZ = 0;

        VistaRenderConfig m_config;
        VistaRenderMode   m_mode = VistaRenderMode::SeamlessResidency;

        UnitOccupancyFn m_occupied;
        KnownEmptyFn    m_knownEmpty;

        static constexpr size_t kMaxRecordedHoles = 512;

        // Requests are the frame's actual output, not a diagnostic, but a traversal that
        // held coarse over a cold region could name thousands of units in one build. The
        // needed set is rebuilt every frame, so a capped list costs at most a frame of
        // latency on whatever falls off the end; an uncapped one costs the frame.
        static constexpr size_t kMaxPlugRequests = 4096;

        std::vector<VistaNode>        m_list;
        std::vector<VistaPlugRequest> m_plugs;
        std::vector<VistaHole>        m_holes;
        std::vector<svo::PageKey>     m_dependencies;

        std::vector<MeshDrawItem> m_draw[svo::SVO_MAX_LODS];

        VistaRenderStats m_stats;

        // occupied() is const and is the hot path, so the accumulation lives here and is
        // copied into m_stats at the end of build().
        mutable uint32_t m_occupancyCalls = 0;
        mutable uint64_t m_occupancyNanos = 0;

        // (lod << 32) | unitIdx -> resolvable. One build's worth; the recursion revisits
        // the same subtree once per sibling without it.
        std::unordered_map<uint64_t, uint8_t> m_resolvable;
    };

}
