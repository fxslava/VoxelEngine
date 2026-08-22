#include "compute/svo/offlineVoxelizer.h"

#include "compute/svo/coarsePageSpace.h"
#include "compute/svo/csgCompiler.h"
#include "core/logger.h"

#include <algorithm>
#include <set>

namespace compute::svo {

    namespace {
        // ══ WHAT A VOXELIZED PAGE ACTUALLY COSTS ═══════════════════════════════
        //
        // ⚠️ THIS WAS 1,970 B AND THE DIALOG QUOTED SIX TIMES LESS THAN THE PASS
        // SPENT. That figure is §0.12.5's, measured on TERRAIN chunks banked out
        // of the global arena -- mostly-uniform pages with a thin surface band,
        // which is the population the codec was tuned against. An isolated
        // LAYER's field is not that population: it is a narrow band wrapped
        // around a shape with air on both sides of it, and it compresses several
        // times worse.
        //
        // Measured on the two fixtures, over the FOOTPRINT (which is what the
        // estimate multiplies -- pages proved to be air are never stored, and
        // there are a lot of them):
        //
        //     Untitled.scene    34.61 MiB /  3,156 pages = 11,499 B
        //     Big.scene        151.90 MiB / 17,706 pages =  8,996 B
        //
        // 11 KiB quotes Untitled at 33.9 MiB against 34.61 actual, and Big at
        // 190 MiB against 151.90 -- i.e. it errs HIGH on the larger layer, which
        // is the only safe direction for a number whose job is to stop a
        // 150-megabyte commitment being a surprise.
        //
        // Still an estimate, and the panel says so: a layer over mostly-air
        // chunks costs far less and one over solid rock somewhat more.
        constexpr uint64_t kMeasuredBytesPerChunk = 11264;

        /// One sector's worth of pages, which is the whole scratch pool.
        constexpr size_t kScratchBytes = size_t(kPagesPerSector) * SVO_PAGE_VOXELS;
    }

    // =======================================================================
    // LIFECYCLE
    // =======================================================================

    bool OfflineVoxelizer::initialize(CudaManager* cuda, SvoManager* svo) {
        if (!cuda || !svo) return false;
        destroy();

        m_cuda = cuda;
        m_svo  = svo;

        // ⚠️ ITS OWN STREAM, NON-BLOCKING. Two properties, both required:
        //
        //   * a voxelize must not serialise against the frame, which a stream that
        //     synchronises with the legacy default stream would do;
        //   * the evaluator below reuses one device chunk list and one program
        //     blob across the groups of a dispatch, which is safe because a
        //     stream serialises -- PER STREAM. One evaluator, one stream, one
        //     driver. Shift 22 paid for that lesson with an illegal address.
        if (cuStreamCreate(&m_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
            LOG_ERROR("[OfflineVoxelizer] Could not create a voxelize stream.");
            m_stream = nullptr;
            destroy();
            return false;
        }

        // THE ISOLATION, IN ONE ALLOCATION. Every voxel this class writes lands
        // in these 2 MiB. Nothing else in the engine holds the pointer, so a voxelize
        // cannot displace a resident chunk, cannot be evicted mid-encode, and
        // cannot be read by the renderer half-written.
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

    // =======================================================================
    // ONE SECTOR
    //
    // Evaluate every in-footprint page into its own scratch slot, then encode
    // all of them as one container. The slot IS the sector slot, so the codec's
    // "container entry i pairs with the i-th set bit of the occupancy" rule is
    // satisfied by construction rather than by a sort -- there is no order in
    // which the pages could be gathered that would disagree with the mask.
    // =======================================================================

    bool OfflineVoxelizer::voxelizeSector(const OfflineVoxelizeRequest& request, const SectorSpace& space,
                                      uint32_t lod, uint32_t sectorIndex,
                                      OfflineVoxelizeResult& out) {
        const SvoWorldConfig config = m_svo->getWorldConfig();
        const PageBox&       box    = out.footprint.box[lod];

        // Cleared once for the whole sector. Every page the evaluator LAUNCHES is
        // written in full ("NO READ AT ALL" -- csg_eval.cu), but a page whose
        // program folded away is not launched at all, so without this the slot
        // would carry the previous sector's density. That is the classic
        // "geometry from somewhere else" and it would decode without complaint.
        if (cuMemsetD8Async(m_dScratch, 0, kScratchBytes, m_stream) != CUDA_SUCCESS) {
            LOG_ERROR("[OfflineVoxelizer] Could not clear the voxelize scratch for LOD{} sector {}.",
                      lod, sectorIndex);
            return false;
        }

        const float voxelStep = voxelizeStep(config, lod);

        // ⚠️ THE BAND SCALES WITH THE CASCADE, and the request's is the FINE
        // one. A coarse page quantises over a band proportional to the voxel it
        // is sampling at, or the surface it reconstructs is sharper than its own
        // sampling rate can carry -- `CoarsePager::fill()` derives it the same
        // way and says so. Passing the fine band at LOD2 makes the far field's
        // narrow band four times too thin, which reads as a broken LOD
        // transition rather than as a quantisation choice.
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
        encode.storage     = request.storage;

        m_params.clear();
        m_refs.clear();

        for (uint32_t slot = 0; slot < kPagesPerSector; ++slot) {
            const uint32_t page = space.pageAt(sectorIndex, slot);
            if (page == UINT32_MAX) continue;     // sector straddles the grid's edge

            const PageCoord coord = pageCoordIn(space, page);
            if (!coord.valid) continue;

            // Only the pages inside the layer's footprint. A sector straddling
            // the edge of it would otherwise voxelize world the layer never touched
            // -- which costs bytes for density the remaining CSG stack describes
            // perfectly well, and makes the layer claim coverage it does not have.
            if (!box.contains(coord.x, coord.y, coord.z)) continue;

            // ── IS THIS PAGE AIR FOR THIS LAYER? ─────────────────────────────
            //
            // Asked on the CPU, per page, BEFORE the batch is built. The
            // alternative is to let the evaluator decide and read its aggregate
            // DispatchStats, which reports how many pages folded away but not
            // WHICH -- and the occupancy mask needs which.
            //
            // It costs a second compile of a program the evaluator will compile
            // again. That is a few hundred nanoseconds against an encode, and it
            // buys the one thing worth having here: the pages of a sector go to
            // the device as ONE dispatch, deduped and grouped, instead of 64.
            const WorldBounds query = (lod == 0)
                ? csgChunkQueryBounds(config, (int32_t)coord.x, (int32_t)coord.y, (int32_t)coord.z)
                : csgCoarseQueryBounds(config, (int32_t)coord.x, (int32_t)coord.y,
                                       (int32_t)coord.z, lod);

            const CsgProgramBuild probe = compileCsgProgram(*request.tree, query,
                                                            request.layerUuid);
            if (probe.isBaseOnly) {
                // Provably nothing for this layer. NOT STORED -- see
                // OfflineVoxelizeStats::emptyPages. The compositor's answer for a
                // page a layer does not hold is "contribute nothing", which is
                // exactly what a stored page of air would have contributed.
                ++out.stats.emptyPages;
                continue;
            }

            RockChunkParams params{};
            params.cx        = static_cast<uint16_t>(coord.x);
            params.cy        = static_cast<uint16_t>(coord.y);
            params.cz        = static_cast<uint16_t>(coord.z);
            params.pageIndex = slot;             // THE SCRATCH SLOT == THE SECTOR SLOT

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

        if (m_params.empty()) return true;        // nothing of this layer here

        m_csg.evaluateInto(m_params, m_refs, bandMetres, m_stream, target);

        // ── ENCODE, AND WAIT ────────────────────────────────────────────────
        //
        // `begin()` orders the gather and the launch behind the evaluation on the
        // same stream, so no synchronise is needed between them; `drain()` is
        // what turns the two-hop readback into a blocking call. This is the one
        // place the voxelize stalls, and it stalls a worker thread.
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

    // =======================================================================
    // THE VOXELIZE PASS
    // =======================================================================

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

        // The cascades' sector grids, derived from the world's chunk grid. The
        // layer's own store is keyed in a space of exactly these dimensions
        // (VoxelLayer::initialize), so a container filed under sector k here is
        // read back from sector k there.
        CascadeSectorSpace space;
        if (!space.initialize(config.gridX, config.gridY, config.gridZ)) {
            LOG_ERROR("[OfflineVoxelizer] The world's sector space would not come up.");
            return false;
        }

        // ⚠️ THE EVALUATOR COMPILES AGAINST ITS OWN TREE, AND THIS IS WHERE IT
        // GETS ONE. `evaluateInto()` reads `m_tree`, not the tree in the request
        // -- so without this the whole footprint compiles against an EMPTY tree,
        // every page folds to air, and the voxelize reports pages written and
        // containers encoded while every one of them is zeroes. It fails as a
        // layer that composites to nothing, which is indistinguishable from a
        // coordinate bug and was mistaken for one.
        //
        // A copy, once per voxelize, of a structure that is tens of nodes.
        m_csg.adoptTree(*request.tree);

        if (control) {
            control->pagesTotal.store(out.footprint.totalPages(), std::memory_order_relaxed);
            control->pagesDone.store(0, std::memory_order_relaxed);
        }

        LOG_INFO("[OfflineVoxelizer] Voxelizing layer {:016x}: {} pages across {} cascade(s), "
                 "~{:.1f} MiB of L2, on private scratch.",
                 request.layerUuid, out.footprint.totalPages(),
                 std::min(request.maxLod, uint32_t(SVO_MAX_LODS)),
                 estimateVoxelizeBytes(out.footprint) / (1024.0 * 1024.0));

        bool ok = true;

        for (uint32_t lod = 0; lod < SVO_MAX_LODS; ++lod) {
            const PageBox& box = out.footprint.box[lod];
            if (box.empty) continue;

            const SectorSpace* cascade = space.cascade(lod);
            if (!cascade || !cascade->isValid()) continue;

            // The sectors this cascade's footprint touches, once and in ascending
            // order. Built up front so the walk never searches, and SORTED
            // because a store keyed by sector is written once per sector -- an
            // order that revisited one would make `putSector()` merge, which is
            // correct but is work for nothing.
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
                // Polled between sectors and not inside one: a sector is the unit
                // that is either encoded or not, and abandoning one half way
                // leaves the encoder mid-flight.
                if (control && control->cancel.load(std::memory_order_relaxed)) {
                    LOG_INFO("[OfflineVoxelizer] Voxelize of layer {:016x} cancelled at LOD{}.",
                             request.layerUuid, lod);
                    return false;
                }

                if (!voxelizeSector(request, *cascade, lod, sector, out)) ok = false;

                // Every slot of the sector, whether it was in the footprint or
                // not -- the bar is a measure of the WALK, and a sector at the
                // edge of the box is as much of it as one in the middle.
                if (control) {
                    control->pagesDone.fetch_add(kPagesPerSector, std::memory_order_relaxed);
                }
            }
        }

        // ⚠️ ALL OR NOTHING. A voxelize that lost a sector is a layer with a hole in
        // it, and a hole in a layer whose primitives are about to be destroyed is
        // permanent. The caller discards the whole result rather than installing
        // a layer that is almost right.
        out.ok = ok && out.stats.encodeFailures == 0;

        LOG_INFO("[OfflineVoxelizer] Layer {:016x} voxelized: {} sectors, {} pages [{}], {} empty "
                 "pages skipped, {:.2f} MiB. {}",
                 request.layerUuid, out.stats.sectorsEncoded, out.stats.totalWritten(),
                 formatPerCascade(out.stats.written), out.stats.emptyPages,
                 out.stats.bytes / (1024.0 * 1024.0),
                 out.ok ? "Complete." : "INCOMPLETE -- the result must be discarded.");

        return out.ok;
    }

    // =======================================================================
    // INSTALLING
    // =======================================================================

    bool installVoxelize(const OfflineVoxelizeResult& result, SectorBitstreamStore& store) {
        if (!result.ok || !store.isReady()) return false;

        bool ok = true;
        for (const VoxelizedSector& sector : result.sectors) {
            if (sector.container.empty()) continue;

            // The class travels on the voxelize request and is applied per sector by
            // the encoder's own record of it -- but putSector() takes it
            // explicitly, so it is read back off the container's own entry rather
            // than assumed. `Voxelized` is the only class a fresh voxelize can be:
            // nothing can rebuild these bytes until a `.voxel` exists.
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

} // namespace compute::svo
