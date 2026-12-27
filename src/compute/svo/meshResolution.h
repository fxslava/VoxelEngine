#pragma once

#include "compute/memory/meshBudget.h"
#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/svoManager.h"

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace compute::svo { class VoxelLayerRegistry; }

namespace compute::render {
    enum class ChunkMeshState : uint8_t {
        Empty,
        Baking,
        Resident,
        Stale
    };

    inline constexpr uint32_t kInvalidMeshKey = 0xFFFFFFFFu;

    struct MeshRun {
        uint32_t firstVertex = 0;
        uint32_t vertexCount = 0;
        uint32_t capacity    = 0;

        // The storage slot, and the identity that slot was handed out for. The tag alone is
        // a recyclable index: resolving through it after the slot has been reassigned reads
        // whatever moved in. The key is what makes a run name one (chunk, cascade) forever.
        uint32_t storageTag  = 0;
        uint32_t storageKey  = kInvalidMeshKey;

        bool valid() const { return capacity > 0; }
    };

    struct ResolutionRecord {
        uint32_t macroIdx = 0;
        MeshRun  lod[svo::SVO_MAX_LODS];

        uint16_t fallbackMask = 0;
        uint16_t staleMask = 0;

        ChunkMeshState state      = ChunkMeshState::Empty;
        uint64_t       generation = 0;
        uint32_t       cx = 0, cy = 0, cz = 0;

        // Last visibility feedback epoch. Publication, invalidation and building
        // draw lists do not imply camera visibility.
        uint64_t lastUsedTick = 0;
        uint64_t selectedAt[svo::SVO_MAX_LODS]{};

        bool hasGeometry() const {
            for (const auto& run : lod) if (run.valid()) return true;
            return false;
        }
    };

    struct PendingResolution {
        uint32_t macroIdx   = 0;
        uint32_t cx = 0, cy = 0, cz = 0;
        uint64_t generation = 0;
        MeshRun  lod[svo::SVO_MAX_LODS];

        uint16_t lodMask = static_cast<uint16_t>((1u << svo::SVO_MAX_LODS) - 1u);

        uint16_t fallbackMask = 0;
    };

    class IMeshRunSource {
    public:
        virtual ~IMeshRunSource() = default;

        virtual MeshRun resolveRun(const MeshRun& stored) const = 0;
    };

    struct ReleasedRun {
        uint32_t macroIdx = 0;
        uint32_t lod      = 0;
        MeshRun  run;
    };

    struct MeshDrawItem {
        uint32_t vertexCount = 0;
        uint32_t firstVertex = 0;
    };

    struct MeshLodBlend {
        uint32_t solidCount   = 0;
        uint32_t fadeOutCount = 0;
        uint32_t fadeInCount  = 0;

        uint32_t proceduralCount = 0;
        uint32_t layerCount      = 0;
        uint32_t fallbackCount   = 0;

        float fadeOutBoundary = 0.0f;
        float fadeInBoundary  = 0.0f;

        float halfWidth = 0.0f;
    };

    class MeshResolution {
    public:
        void publish(const PendingResolution& pending, std::vector<ReleasedRun>& released);

        void markStale(uint32_t macroIdx, uint16_t lodMask = UINT16_MAX);

        void evict(uint32_t macroIdx, std::vector<ReleasedRun>& released);

        void clear();

        MeshRun resolveRun(const MeshRun& stored) const {
            return m_runSource ? m_runSource->resolveRun(stored) : stored;
        }

        void setRunSource(const IMeshRunSource* source) { m_runSource = source; }

        const ResolutionRecord* find(uint32_t macroIdx) const;
        ChunkMeshState stateOf(uint32_t macroIdx) const;
        size_t residentChunks() const { return m_records.size(); }

        const std::unordered_map<uint32_t, ResolutionRecord>& records() const { return m_records; }

        bool isKnownEmptyAt(uint32_t macroIdx, uint64_t generation) const {
            const auto it = m_emptyChunks.find(macroIdx);
            return it != m_emptyChunks.end() && it->second == generation;
        }

        size_t knownEmptyChunks() const { return m_emptyChunks.size(); }

        uint64_t selectionTick() const { return m_visibilityEpoch; }
        void beginSelection() { ++m_visibilityEpoch; m_visibleChunks.clear(); }
        void selectRun(uint32_t macro, uint32_t lod);
        void setVisibleChunks(const uint32_t* macroIds, uint32_t count);
        size_t visibleChunkCount() const { return m_visibleChunks.size(); }

        uint64_t residentVertices() const;

        struct CoarseDrawGrid {
            uint32_t gridX = 0, gridY = 0, gridZ = 0;

            const svo::VoxelLayerRegistry* layers = nullptr;

            bool coarse[svo::SVO_MAX_LODS] = {};

            bool any() const {
                for (bool c : coarse) if (c) return true;
                return false;
            }
        };

        void buildDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                            const float* lodMinDist, const float* lodMaxDist,
                            float blendVoxels = 0.0f,
                            const CoarseDrawGrid& coarseGrid = {});

        const std::vector<MeshDrawItem>& drawList(uint32_t lod) const { return m_drawLists[lod]; }

        uint32_t drawSolidCount(uint32_t lod) const { return m_drawSolid[lod]; }
        uint32_t drawFadeOutCount(uint32_t lod) const { return m_drawFadeOut[lod]; }
        uint32_t drawFadeInCount(uint32_t lod) const {
            return static_cast<uint32_t>(m_drawLists[lod].size()) - m_drawSolid[lod] - m_drawFadeOut[lod];
        }

        uint32_t drawProceduralCount(uint32_t lod) const { return m_drawProcedural[lod]; }
        uint32_t drawLayerCount(uint32_t lod) const { return m_drawLayer[lod]; }
        uint32_t drawFallbackCount(uint32_t lod) const { return m_drawFallback[lod]; }

        struct DrawResolution {
            uint32_t exactUnits    = 0;
            uint32_t coarserUnits  = 0;
            uint32_t plugUnits     = 0;

            uint32_t holeUnits     = 0;
        };
        const DrawResolution& drawResolution() const { return m_drawResolution; }

        // A record the draw walk could draw nothing for. `storedMask` is the cascades the
        // record still names a run at and `resolvedMask` the ones the pool still holds:
        // stored-but-unresolved is a run that outlived its block, stored == 0 is a record
        // that was stamped Resident and then gave every cascade back.
        struct DrawHole {
            uint32_t macroIdx = 0;
            uint32_t cx = 0, cy = 0, cz = 0;
            uint32_t desired  = svo::SVO_MAX_LODS;

            uint16_t storedMask   = 0;
            uint16_t resolvedMask = 0;
            uint16_t fallbackMask = 0;

            // Why the grouped-cover path refused every cascade. A cascade is only drawable
            // through its group once it is coarse, has a group, is not marked needsFiner,
            // and its anchor record holds a run -- these are those four gates, per cascade.
            uint16_t coarseMask     = 0;
            uint16_t groupValidMask = 0;
            uint16_t needsFinerMask = 0;
            uint16_t anchorRunMask  = 0;

            uint32_t finestMesh = svo::SVO_MAX_LODS;

            ChunkMeshState state = ChunkMeshState::Empty;
        };
        const std::vector<DrawHole>& drawHoles() const { return m_drawHoles; }

        uint32_t drawnVertices(uint32_t lod) const { return m_drawnVertices[lod]; }

        // Capacity only. The camera position that used to decide which cascades a record
        // was ALLOWED to keep now only orders the sweep once the ceiling is already
        // breached -- see compute::memory::planMeshBudget.
        memory::MeshBudgetPlan enforceBudget(float camVoxX, float camVoxY, float camVoxZ,
                                             const memory::MeshBudgetCeiling& ceiling,
                                             std::vector<ReleasedRun>& released,
                                               const std::unordered_set<uint64_t>* demand = nullptr,
                                               const std::unordered_set<uint64_t>* priority = nullptr);

        uint64_t visibilityEpoch() const { return m_visibilityEpoch; }

    private:
        enum class DrawLabel : uint8_t { Procedural = 0, Layer = 1, Fallback = 2 };

        void pushLabelled(uint32_t lod, const MeshRun& run, DrawLabel label);

        void sealSolidRuns();

        void noteResolution(const ResolutionRecord& record, uint32_t chosen, uint32_t desired);
        DrawHole* noteHole(const ResolutionRecord& record, uint32_t desired);

        static constexpr size_t kMaxRecordedDrawHoles = 256;

        std::vector<DrawHole> m_drawHoles;

        DrawLabel labelFor(const ResolutionRecord& record, uint32_t lod,
                           const CoarseDrawGrid& grid) const;

        const ResolutionRecord* findGroupAnchorRecord(uint32_t groupIndex, uint32_t lod,
                                                      const CoarseDrawGrid& grid) const;

        void buildCoarseDrawLists(float camVoxX, float camVoxY, float camVoxZ,
                                  const float* lodMinDist, const float* lodMaxDist,
                                  const CoarseDrawGrid& grid);

        const IMeshRunSource* m_runSource = nullptr;

        std::unordered_map<uint32_t, ResolutionRecord> m_records;

        uint64_t m_visibilityEpoch = 0;

        std::unordered_map<uint32_t, uint64_t> m_emptyChunks;

        std::unordered_set<uint32_t> m_visibleChunks;

        std::vector<MeshDrawItem> m_drawLists[svo::SVO_MAX_LODS];
        uint32_t m_drawnVertices[svo::SVO_MAX_LODS] = {0};

        uint32_t m_drawSolid[svo::SVO_MAX_LODS]      = {0};
        uint32_t m_drawFadeOut[svo::SVO_MAX_LODS]    = {0};
        uint32_t m_drawProcedural[svo::SVO_MAX_LODS] = {0};
        uint32_t m_drawLayer[svo::SVO_MAX_LODS]      = {0};
        uint32_t m_drawFallback[svo::SVO_MAX_LODS]   = {0};

        DrawResolution m_drawResolution;

        std::vector<MeshDrawItem> m_fadeOut[svo::SVO_MAX_LODS];
        std::vector<MeshDrawItem> m_fadeIn[svo::SVO_MAX_LODS];
        std::vector<MeshDrawItem> m_layerRun[svo::SVO_MAX_LODS];
        std::vector<MeshDrawItem> m_fallbackRun[svo::SVO_MAX_LODS];

        // A group is drawn by ONE run covering its whole volume, so the choice is all or
        // nothing: either the group draws coarse, or every member of it draws finer. The
        // old code split on "any member can be finer", which left the members that could
        // not go finer with nothing to draw -- their own run at this cascade IS the group
        // run they were just refused. Splitting needs every member coverable, not one.
        struct GroupSplit {
            uint32_t members    = 0;
            uint32_t canBeFiner = 0;
            uint8_t  wantsFiner = 0;

            bool splits() const { return wantsFiner != 0 && members != 0 && canBeFiner == members; }
        };
        std::unordered_map<uint32_t, GroupSplit> m_groupSplit[svo::SVO_MAX_LODS];
        std::unordered_map<uint32_t, uint8_t>    m_groupEmitted[svo::SVO_MAX_LODS];

        struct DrawEntry {
            uint32_t macroIdx = 0;
            const ResolutionRecord* record = nullptr;
            float    dist = 0.0f;

            uint32_t desired = svo::SVO_MAX_LODS;

            uint32_t finestMesh = svo::SVO_MAX_LODS;

            uint32_t group[svo::SVO_MAX_LODS] = {0};
        };
        std::vector<DrawEntry> m_drawEntries;
    };

}
