#include "compute/svo/offlineVoxelizer.h"

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/csgCompiler.h"
#include "compute/svo/voxelLayer.h"
#include "core/logger.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <io.h>

namespace compute::svo {
    namespace {
        constexpr uint64_t kMeasuredBytesPerChunk = 11264;


        constexpr size_t kScratchBytes = size_t(kPagesPerSector) * SVO_PAGE_VOXELS;

        // Enumerate the exact sector rectangle once in y,z,x order. Building a set
        // of sectors by walking every page cost memory proportional to the entire bake.
        struct SectorRange {
            uint32_t x, y, z, nx, ny, nz;
            explicit SectorRange(const PageBox& box)
                : x(box.minX / kSectorEdge), y(box.minY / kSectorEdge), z(box.minZ / kSectorEdge),
                  nx(box.maxX / kSectorEdge - x + 1), ny(box.maxY / kSectorEdge - y + 1),
                  nz(box.maxZ / kSectorEdge - z + 1) {}

            uint32_t count() const { return nx * ny * nz; }
            uint32_t at(uint32_t n, SectorGrid grid) const {
                return (y + n / (nx * nz)) * grid.x * grid.z
                     + (z + n / nx % nz) * grid.x + x + n % nx;
            }
        };

        // A private sidecar is invisible until the worker has synced, closed and
        // indexed it. The scene owner publishes the prepared layer on success.
        class BakeFile {
        public:
            ~BakeFile() {
                if (file) std::fclose(file);
                if (!path.empty()) {
                    std::error_code ec;
                    std::filesystem::remove(path, ec);
                }
            }

            bool begin(VoxelLayer& layer, const VoxelizeFootprint& footprint,
                       VoxelStorageMode storage) {
                if (!layer.isReady() || layer.publication() || layer.isFileBacked()
                    || layer.storageMode() != storage) return false;
                const auto& d = layer.desc();
                header.uuid = d.uuid;
                header.name = d.name;
                header.blend = d.blend;
                header.blendRadius = d.blendRadius;
                header.order = d.order;
                header.minCx = d.minCx; header.minCy = d.minCy; header.minCz = d.minCz;
                header.maxCx = d.maxCx; header.maxCy = d.maxCy; header.maxCz = d.maxCz;
                layer.authoredGrid(header.gridX, header.gridY, header.gridZ);
                header.storage = storage;

                uint64_t count = 0;
                for (const auto& box : footprint.box) {
                    if (!box.empty) count += SectorRange(box).count();
                }
                constexpr uint64_t maxSectors = 1024 * 1024; // 32 MiB of directory metadata
                if (count > maxSectors) {
                    LOG_ERROR("[OfflineVoxelizer] {} sectors exceed the {} sector directory cap.",
                              count, maxSectors);
                    return false;
                }
                reserved = count * VoxelLayerFile::directoryEntryBytes;
                offset = VoxelLayerFile::encodeHeader(header, 0).size() + reserved;
                std::error_code ec;
                auto tmp = std::filesystem::temp_directory_path(ec);
                if (ec) return false;
                const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
                tmp /= "voxel-bake-" + std::to_string(d.uuid) + "-" + std::to_string(stamp)
                     + ".voxel";
                const auto name = tmp.string();
                if (fopen_s(&file, name.c_str(), "wbx") != 0 || !file) return false;
                path = name;
                return _fseeki64(file, static_cast<int64_t>(offset), SEEK_SET) == 0;
            }

            bool append(const VoxelizedSectorView& sector) {
                if (!file || !sector.container || !sector.bytes || sector.bytes > UINT32_MAX
                    || !sector.occupancy || directory.size() >= reserved) return false;
                if (std::fwrite(sector.container, 1, sector.bytes, file) != sector.bytes) return false;
                VoxelLayerFile::appendEntry(directory, {sector.lod, sector.sectorIndex,
                    sector.occupancy, offset, static_cast<uint32_t>(sector.bytes)});
                offset += sector.bytes;
                return true;
            }

            bool finish(VoxelLayer& layer) {
                if (!file || directory.empty()) return false;
                auto count = uint32_t(directory.size() / VoxelLayerFile::directoryEntryBytes);
                const auto head = VoxelLayerFile::encodeHeader(header, count);
                if (_fseeki64(file, 0, SEEK_SET) != 0
                    || std::fwrite(head.data(), 1, head.size(), file) != head.size()
                    || std::fwrite(directory.data(), 1, directory.size(), file) != directory.size()
                    || std::fflush(file) != 0 || _commit(_fileno(file)) != 0) return false;
                const int status = std::fclose(file);
                file = nullptr;
                std::vector<uint8_t>().swap(directory);
                if (status != 0 || !layer.adoptBake(path)) return false;
                path.clear();
                return true;
            }

        private:
            VoxelLayerFileHeader header;
            std::FILE* file = nullptr;
            std::string path;
            uint64_t offset = 0, reserved = 0;
            std::vector<uint8_t> directory;
        };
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
                                      OfflineVoxelizeResult& out, bool& outRejected) {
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
        encode.canonicalRecords = true;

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

            // Overflow FIRST. A coarse cascade's query box captures 2^lod times as many
            // primitives as a chunk's, so on a scene with a field of them the probe stops
            // fitting one program somewhere around LOD4 -- and it reports that as
            // isBaseOnly. Skipping on that wrote a .voxel with LOD0-LOD3 complete, 9 of
            // 64 pages at LOD4 and nothing above, which is the whole far field missing
            // from the bake. The page is kept; CsgEvaluator splits the box to fill it.
            if (probe.overflowed) ++out.stats.overflowPages;

            if (probe.isBaseOnly && !probe.overflowed) {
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

        const CsgEvaluator::DispatchStats dispatch =
            m_csg.evaluateInto(m_params, m_refs, bandMetres, m_stream, target);
        out.stats.truncatedPieces += dispatch.truncated;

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

        VoxelizedSectorView view;
        view.lod         = lod;
        view.sectorIndex = sectorIndex;
        view.occupancy   = encode.occupancy;
        view.container   = m_encoder.container();
        view.bytes       = m_encoder.containerBytes();

        const size_t bytes    = view.bytes;
        const bool   accepted = request.sink(view);

        m_encoder.finish();

        if (!accepted) {
            LOG_ERROR("[OfflineVoxelizer] LOD{} sector {} was refused by the layer it was being "
                      "streamed into; {} page(s) of this layer have no copy and nothing can "
                      "rebuild them.", lod, sectorIndex, encode.pageIndices.size());
            ++out.stats.sinkRejections;
            outRejected = true;
            return false;
        }

        out.stats.bytes += bytes;
        out.stats.written[lod] += encode.pageIndices.size();
        ++out.stats.sectorsEncoded;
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

    bool OfflineVoxelizer::voxelizeLayer(const OfflineVoxelizeRequest& input, OfflineVoxelizeResult& out,
                                     VoxelizeControl* control) {
        out = OfflineVoxelizeResult{};
        auto request = input;
        if (request.fileLayer && request.sink) return false;

        if (!isReady() || !request.tree || (!request.sink && !request.fileLayer)) {
            LOG_ERROR("[OfflineVoxelizer] Refusing: {}.",
                      !request.tree  ? "no CSG tree was handed over"
                      : !request.sink ? "no sector sink was handed over, so every encoded sector "
                                        "would be dropped the moment it was produced"
                                      : "not initialised");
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

        BakeFile bake;
        if (request.fileLayer) {
            if (!bake.begin(*request.fileLayer, out.footprint, storage)) return false;
            request.sink = [&bake](const VoxelizedSectorView& view) { return bake.append(view); };
        }

        m_csg.adoptTree(*request.tree);


        LOG_INFO("[OfflineVoxelizer] Voxelizing layer {:016x}: {} pages across {} cascade(s), "
                 "~{:.1f} MiB of L2, {} storage, on private scratch.",
                 request.layerUuid, out.footprint.totalPages(),
                 std::min(request.maxLod, uint32_t(SVO_MAX_LODS)),
                 estimateVoxelizeBytes(out.footprint, storage) / (1024.0 * 1024.0),
                 toString(storage));

        std::vector<uint32_t> cascades;
        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            if (out.footprint.box[lod].empty) continue;

            const SectorSpace* cascade = space.cascade(lod);
            if (!cascade || !cascade->isValid()) continue;

            cascades.push_back(lod);
        }

        core::AsyncProgress* progress = control ? control->progress : nullptr;

        const uint32_t reserved   = control ? control->reservedPhases : 0;
        const uint32_t phaseCount = static_cast<uint32_t>(cascades.size()) + reserved;

        bool ok = true;

        for (uint32_t phase = 0; phase < cascades.size(); ++phase) {
            const uint32_t lod = cascades[phase];

            const PageBox&     box     = out.footprint.box[lod];
            const SectorSpace* cascade = space.cascade(lod);

            if (progress) {
                progress->beginPhase(phase, phaseCount,
                                     "Cascade " + std::to_string(phase + 1) + " of "
                                         + std::to_string(cascades.size()) + " (LOD"
                                         + std::to_string(lod) + ")");
            }


            const SectorRange sectors(box);
            bool rejected = false;
            for (uint32_t done = 0; done < sectors.count(); ++done) {
                const auto sector = sectors.at(done, cascade->sectorGrid());
                if (control && control->cancel.load(std::memory_order_relaxed)) {
                    LOG_INFO("[OfflineVoxelizer] Voxelize of layer {:016x} cancelled at LOD{}.",
                             request.layerUuid, lod);
                    return false;
                }

                if (!voxelizeSector(request, storage, *cascade, lod, sector, out, rejected)) {
                    ok = false;
                }


                if (progress) {
                    progress->setPhaseFraction(static_cast<float>(done + 1)
                                               / static_cast<float>(sectors.count()));
                }

                if (rejected) {
                    LOG_ERROR("[OfflineVoxelizer] Abandoning the bake of layer {:016x} at LOD{}: "
                              "the store it streams into stopped accepting sectors, so every "
                              "cascade after this one would be a hole.", request.layerUuid, lod);
                    out.ok = false;
                    return false;
                }
            }
        }

        out.ok = ok && out.stats.encodeFailures == 0 && out.stats.sinkRejections == 0
              && (!control || !control->cancel.load(std::memory_order_relaxed));
        if (out.ok && request.fileLayer) out.ok = bake.finish(*request.fileLayer);

        LOG_INFO("[OfflineVoxelizer] Layer {:016x} voxelized {}: {} sectors, {} pages [{}], {} "
                 "empty pages skipped, {} split for overflow, {:.2f} MiB. {}",
                 request.layerUuid, toString(storage), out.stats.sectorsEncoded,
                 out.stats.totalWritten(),
                 formatPerCascade(out.stats.written), out.stats.emptyPages,
                 out.stats.overflowPages,
                 out.stats.bytes / (1024.0 * 1024.0),
                 out.ok ? "Complete." : "INCOMPLETE -- the layer must be discarded.");

        if (out.stats.truncatedPieces > 0) {
            LOG_WARN("[OfflineVoxelizer] {} split piece(s) were still over the leaf budget at a "
                     "single voxel, so their density is a TRUNCATED CSG rather than the real "
                     "one. The bake is complete but approximate there; kCsgMaxLeaves is the "
                     "knob.", out.stats.truncatedPieces);
        }

        return out.ok;
    }

    SectorSink sectorStoreSink(SectorBitstreamStore& store) {
        SectorBitstreamStore* target = &store;

        return [target](const VoxelizedSectorView& sector) {
            if (!target->isReady() || !sector.container || sector.bytes == 0) return false;

            if (!target->putSector(sector.lod, sector.sectorIndex,
                                   sector.container, sector.bytes,
                                   BitstreamClass::Voxelized)) {
                LOG_ERROR("[OfflineVoxelizer] LOD{} sector {} was rejected by the layer's store; "
                          "{} bytes of density nothing can rebuild have been dropped.",
                          sector.lod, sector.sectorIndex,
                          static_cast<uint32_t>(sector.bytes));
                return false;
            }
            return true;
        };
    }

    uint64_t estimateVoxelizeBytes(const VoxelizeFootprint& footprint) {
        return footprint.totalPages() * kMeasuredBytesPerChunk;
    }

    uint64_t estimateVoxelizeBytes(const VoxelizeFootprint& footprint, VoxelStorageMode storage) {
        if (storage != VoxelStorageMode::Raw) return estimateVoxelizeBytes(footprint);
        return footprint.totalPages() * rawBytesPerChunk();
    }

}
