#include "compute/svo/offlineVoxelizer.h"

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/csgCompiler.h"
#include "core/logger.h"

#include <algorithm>
#include <set>

namespace compute::svo {
    namespace {
        constexpr uint64_t kMeasuredBytesPerChunk = 11264;

        constexpr uint64_t kRawBytesPerChunk = uint64_t(SVO_PAGE_VOXELS) + kVoxelTOCEntrySize;

        constexpr size_t kScratchBytes = size_t(kPagesPerSector) * SVO_PAGE_VOXELS;
    }

    bool OfflineVoxelizer::initialize(CudaManager* cuda, SvoManager* svo) {
        if (!cuda || !svo) return false;
        destroy();

        m_cuda = cuda;
        m_svo  = svo;

        if (cuStreamCreate(&m_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
            LOG_ERROR("[OfflineVoxelizer] Could not create a voxelize stream.");
            m_stream = nullptr;
            destroy();
            return false;
        }

        if (cuMemAlloc(&m_dScratch, kScratchBytes) != CUDA_SUCCESS) {
            LOG_ERROR("[OfflineVoxelizer] Out of VRAM allocating the {} KiB voxelize scratch.",
                      kScratchBytes / 1024);
            m_dScratch = 0;
            destroy();
            return false;
        }

        if (!m_csg.initialize(cuda, svo)) {
            LOG_ERROR("[OfflineVoxelizer] The voxelize's own CSG evaluator would not come up.");
            destroy();
            return false;
        }

        if (!m_encoder.initialize(cuda)) {
            LOG_ERROR("[OfflineVoxelizer] The voxelize's own sector encoder would not come up.");
            destroy();
            return false;
        }

        m_params.resize(1);
        m_refs.resize(1);

        LOG_INFO("[OfflineVoxelizer] Ready. {} KiB of private scratch, its own stream, its own "
                 "evaluator and encoder -- the density arena and the SVO page tables are not "
                 "reachable from here.", kScratchBytes / 1024);
        return true;
    }

    void OfflineVoxelizer::destroy() {
        m_encoder.destroy();
        m_csg.destroy();

        if (m_dScratch) {
            cuMemFree(m_dScratch);
            m_dScratch = 0;
        }
        if (m_stream) {
            cuStreamDestroy(m_stream);
            m_stream = nullptr;
        }

        m_params.clear();
        m_refs.clear();
        m_svo  = nullptr;
        m_cuda = nullptr;
    }

    bool OfflineVoxelizer::voxelizeSector(const OfflineVoxelizeRequest& request,
                                      VoxelStorageMode storage, const SectorSpace& space,
                                      uint32_t lod, uint32_t sectorIndex,
                                      OfflineVoxelizeResult& out) {
        const SvoWorldConfig config = m_svo->getWorldConfig();
        const PageBox&       box    = out.footprint.box[lod];

        if (cuMemsetD8Async(m_dScratch, 0, kScratchBytes, m_stream) != CUDA_SUCCESS) {
            LOG_ERROR("[OfflineVoxelizer] Could not clear the voxelize scratch for LOD{} sector {}.",
                      lod, sectorIndex);
            return false;
        }

        const float voxelStep = voxelizeStep(config, lod);

        const float fineBand = request.bandMetres > 0.0f
                             ? request.bandMetres
                             : kDensityBandVoxels * voxelizeStep(config, 0);
        const float bandMetres = fineBand * static_cast<float>(1u << lod);

        CsgEvaluator::CsgFillTarget target;
        target.pool          = m_dScratch;
        target.pageDim       = SVO_PAGE_DIM;
        target.voxelStep     = voxelStep;
        target.lod           = lod;
        target.onlyLayerUuid = request.layerUuid;

        SectorEncodeRequest encode;
        encode.poolBase    = m_dScratch;
        encode.lod         = lod;
        encode.sectorIndex = sectorIndex;
        encode.cls         = request.cls;
        encode.storage     = storage;

        m_params.clear();
        m_refs.clear();

        for (uint32_t slot = 0; slot < kPagesPerSector; ++slot) {
            const uint32_t page = space.pageAt(sectorIndex, slot);
            if (page == UINT32_MAX) continue;

            const PageCoord coord = pageCoordIn(space, page);
            if (!coord.valid) continue;

            if (!box.contains(coord.x, coord.y, coord.z)) continue;

            const WorldBounds query = (lod == 0)
                ? csgChunkQueryBounds(config, (int32_t)coord.x, (int32_t)coord.y, (int32_t)coord.z)
                : csgCoarseQueryBounds(config, (int32_t)coord.x, (int32_t)coord.y,
                                       (int32_t)coord.z, lod);

            const CsgProgramBuild probe = compileCsgProgram(*request.tree, query,
                                                            request.layerUuid);
            if (probe.isBaseOnly) {
                ++out.stats.emptyPages;
                continue;
            }

            RockChunkParams params{};
            params.cx        = static_cast<uint16_t>(coord.x);
            params.cy        = static_cast<uint16_t>(coord.y);
            params.cz        = static_cast<uint16_t>(coord.z);
            params.pageIndex = slot;

            ChunkRef ref{};
            ref.cx       = static_cast<int32_t>(coord.x);
            ref.cy       = static_cast<int32_t>(coord.y);
            ref.cz       = static_cast<int32_t>(coord.z);
            ref.macroIdx = page;

            m_params.push_back(params);
            m_refs.push_back(ref);

            encode.pageIndices.push_back(slot);
            encode.occupancy |= (1ull << slot);
        }

        if (m_params.empty()) return true;

        m_csg.evaluateInto(m_params, m_refs, bandMetres, m_stream, target);

        if (!m_encoder.begin(encode, m_stream)) {
            LOG_ERROR("[OfflineVoxelizer] LOD{} sector {} would not start encoding; {} page(s) of "
                      "this layer have no copy.", lod, sectorIndex, encode.pageIndices.size());
            ++out.stats.encodeFailures;
            return false;
        }

        if (m_encoder.drain() != SectorEncoder::Poll::Completed) {
            m_encoder.finish();
            LOG_ERROR("[OfflineVoxelizer] LOD{} sector {} encoded lossily or malformed; {} page(s) "
                      "of this layer have no copy.", lod, sectorIndex, encode.pageIndices.size());
            ++out.stats.encodeFailures;
            return false;
        }

        VoxelizedSector voxelized;
        voxelized.lod         = lod;
        voxelized.sectorIndex = sectorIndex;
        voxelized.occupancy   = encode.occupancy;
        voxelized.container.assign(m_encoder.container(),
                               m_encoder.container() + m_encoder.containerBytes());
        m_encoder.finish();

        out.stats.bytes += voxelized.container.size();
        out.stats.written[lod] += encode.pageIndices.size();
        ++out.stats.sectorsEncoded;
        out.sectors.push_back(std::move(voxelized));
        return true;
    }

    std::string formatPerCascade(const uint64_t (&perLod)[SVO_MAX_LODS]) {
        std::string out;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (perLod[lod] == 0) continue;
            if (!out.empty()) out += ' ';
            out += "L" + std::to_string(lod) + ":" + std::to_string(perLod[lod]);
        }
        return out.empty() ? std::string("none") : out;
    }

    bool OfflineVoxelizer::voxelizeLayer(const OfflineVoxelizeRequest& request, OfflineVoxelizeResult& out,
                                     VoxelizeControl* control) {
        out = OfflineVoxelizeResult{};

        if (!isReady() || !request.tree) {
            LOG_ERROR("[OfflineVoxelizer] Refusing: {}.",
                      !request.tree ? "no CSG tree was handed over" : "not initialised");
            return false;
        }

        const SvoWorldConfig config = m_svo->getWorldConfig();

        if (!computeVoxelizeFootprint(config, request.maxLod, request.bounds, out.footprint)) {
            LOG_WARN("[OfflineVoxelizer] Refusing: the layer's influence box is empty or lies "
                     "outside the world.");
            return false;
        }

        CascadeSectorSpace space;
        if (!space.initialize(config.gridX, config.gridY, config.gridZ)) {
            LOG_ERROR("[OfflineVoxelizer] The world's sector space would not come up.");
            return false;
        }

        const VoxelStorageMode storage = resolveStorage(request.storage);
        out.storage = storage;

        m_csg.adoptTree(*request.tree);

        if (control) {
            control->pagesTotal.store(out.footprint.totalPages(), std::memory_order_relaxed);
            control->pagesDone.store(0, std::memory_order_relaxed);
        }

        LOG_INFO("[OfflineVoxelizer] Voxelizing layer {:016x}: {} pages across {} cascade(s), "
                 "~{:.1f} MiB of L2, {} storage, on private scratch.",
                 request.layerUuid, out.footprint.totalPages(),
                 std::min(request.maxLod, uint32_t(SVO_MAX_LODS)),
                 estimateVoxelizeBytes(out.footprint, storage) / (1024.0 * 1024.0),
                 toString(storage));

        bool ok = true;

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            const PageBox& box = out.footprint.box[lod];
            if (box.empty) continue;

            const SectorSpace* cascade = space.cascade(lod);
            if (!cascade || !cascade->isValid()) continue;

            std::set<uint32_t> sectors;
            for (uint32_t y = box.minY; y <= box.maxY; ++y) {
                for (uint32_t z = box.minZ; z <= box.maxZ; ++z) {
                    for (uint32_t x = box.minX; x <= box.maxX; ++x) {
                        const uint32_t page = pageIndexIn(*cascade, x, y, z);
                        if (page == UINT32_MAX) continue;

                        const uint32_t sector = cascade->sectorOf(page);
                        if (sector != kInvalidSector) sectors.insert(sector);
                    }
                }
            }

            for (const uint32_t sector : sectors) {
                if (control && control->cancel.load(std::memory_order_relaxed)) {
                    LOG_INFO("[OfflineVoxelizer] Voxelize of layer {:016x} cancelled at LOD{}.",
                             request.layerUuid, lod);
                    return false;
                }

                if (!voxelizeSector(request, storage, *cascade, lod, sector, out)) ok = false;

                if (control) {
                    control->pagesDone.fetch_add(kPagesPerSector, std::memory_order_relaxed);
                }
            }
        }

        out.ok = ok && out.stats.encodeFailures == 0;

        LOG_INFO("[OfflineVoxelizer] Layer {:016x} voxelized {}: {} sectors, {} pages [{}], {} "
                 "empty pages skipped, {:.2f} MiB. {}",
                 request.layerUuid, toString(storage), out.stats.sectorsEncoded,
                 out.stats.totalWritten(),
                 formatPerCascade(out.stats.written), out.stats.emptyPages,
                 out.stats.bytes / (1024.0 * 1024.0),
                 out.ok ? "Complete." : "INCOMPLETE -- the result must be discarded.");

        return out.ok;
    }

    bool installVoxelize(const OfflineVoxelizeResult& result, SectorBitstreamStore& store) {
        if (!result.ok || !store.isReady()) return false;

        bool ok = true;
        for (const VoxelizedSector& sector : result.sectors) {
            if (sector.container.empty()) continue;

            if (!store.putSector(sector.lod, sector.sectorIndex,
                                 sector.container.data(), sector.container.size(),
                                 BitstreamClass::Voxelized)) {
                LOG_ERROR("[OfflineVoxelizer] LOD{} sector {} was rejected by the layer's store; "
                          "{} bytes of density nothing can rebuild have been dropped.",
                          sector.lod, sector.sectorIndex,
                          static_cast<uint32_t>(sector.container.size()));
                ok = false;
            }
        }
        return ok;
    }

    uint64_t estimateVoxelizeBytes(const VoxelizeFootprint& footprint) {
        return footprint.totalPages() * kMeasuredBytesPerChunk;
    }

    uint64_t estimateVoxelizeBytes(const VoxelizeFootprint& footprint, VoxelStorageMode storage) {
        if (storage != VoxelStorageMode::Raw) return estimateVoxelizeBytes(footprint);
        return footprint.totalPages() * kRawBytesPerChunk;
    }

}
