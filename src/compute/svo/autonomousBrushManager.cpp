#include "compute/svo/autonomousBrushManager.h"
#include "compute/svo/rockModifierSystem.h"
#include "compute/svo/sectorCodec.h"
#include "compute/svo/voxelDataProvider.h"
#include "compute/svo/voxelLayer.h"
#include "compute/streaming/packetContainer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <fstream>
#include <future>
#include <thread>

namespace compute::svo {
namespace {
    using Clock = std::chrono::steady_clock;
    constexpr size_t pageBytes = VoxelDataProvider::pageBytes;
    static_assert(pageBytes == SVO_PAGE_BYTES);
    constexpr size_t maxSectorBytes = 8u << 20;

    struct DabCursor {
        BrushDab dab;
        BrushChunkBox box;
        VoxelChunkKey key;

        bool advance() {
            if (++key.x <= box.maxCx) return true;
            key.x = box.minCx;
            if (++key.z <= box.maxCz) return true;
            key.z = box.minCz;
            return ++key.y <= box.maxCy;
        }
    };

    // The worker never borrows a layer, its shared FILE cursor, or an arena pointer.
    std::vector<uint8_t> readSector(std::string path, uint64_t offset, uint32_t bytes) {
        std::ifstream input(path, std::ios::binary);
        std::vector<uint8_t> data(bytes);
        if (!input.seekg(static_cast<std::streamoff>(offset)) ||
            !input.read(reinterpret_cast<char*>(data.data()), bytes)) return {};
        return data;
    }

    struct Slot {
        VoxelChunkKey key;
        uint64_t revision = 0;
        uint64_t lastEdit = 0;
    };

    enum class Phase { Fetch, Generate, Layers, Readback, Commit, Failed };
}

struct AutonomousBrushManager::Impl {
    CudaManager* cuda = nullptr;
    RockModifierSystem* rocks = nullptr;
    VoxelLayerRegistry* layers = nullptr;
    VoxelDataProvider* provider = nullptr;
    SvoWorldConfig world{};
    AutonomousBrushConfig config{};
    AutonomousBrushStats stats{};
    ChunksChangedFn changed;
    CsgEvaluator evaluator;
    SectorDecoder decoder;

    CUstream stream = nullptr;
    CUevent ready = nullptr;
    CUfunction brush = nullptr, composite = nullptr;
    CUdeviceptr pool = 0, scratch = 0, layerPage = 0, dParams = 0, dChanged = 0;
    uint8_t* host = nullptr;
    uint32_t* hChanged = nullptr;
    RockChunkParams* hParams = nullptr;
    std::vector<Slot> slots;
    std::vector<size_t> stackOrder;

    bool open = false;
    BrushChunkBox stroke;
    std::vector<DabCursor> staged;
    std::deque<DabCursor> queue;
    Phase phase = Phase::Fetch;
    uint64_t sourceVersion = 0, treeVersion = 0, layerVersion = 0;
    uint32_t lod = 0;
    size_t layerIndex = 0;
    std::array<VoxelEdit, SVO_MAX_LODS> edits{};
    std::future<std::vector<uint8_t>> fileJob;

    uint8_t* page(uint32_t level) const { return host + pageBytes * level; }
    CUdeviceptr target() const { return scratch + pageBytes * lod; }
    uint64_t layerGeneration() const { return layers ? layers->generation() : 0; }

    bool fail() {
        LOG_ERROR("[Brush] authoring transaction failed at phase {} LOD{}. Last committed revision retained.",
                  static_cast<unsigned>(phase), lod);
        phase = Phase::Failed;
        ++stats.errors;
        return false;
    }

    bool generate() {
        const auto key = edits[lod].key;
        if (cuMemsetD8Async(target(), 0, pageBytes, stream) != CUDA_SUCCESS) return false;
        if (!rocks->hasGenerativeWork()) return true;
        const auto grid = coarseGridFor(world.gridX, world.gridY, world.gridZ, lod);
        const uint32_t index = (key.y * grid.z + key.z) * grid.x + key.x;
        const ChunkRef ref{key.x, key.y, key.z, index};
        hParams[lod] = RockChunkParams{uint16_t(key.x), uint16_t(key.y), uint16_t(key.z), 0, 0, 0};
        if (cuMemcpyHtoDAsync(dParams, hParams + lod, sizeof(RockChunkParams), stream)
                != CUDA_SUCCESS) return false;
        CsgEvaluator::CsgFillTarget fill{};
        fill.sourceTree = &rocks->csgTree();
        fill.pool = target();
        fill.pageDim = SVO_PAGE_DIM;
        fill.voxelStep = coarseWorldStep(world.getVoxelSizeX(), lod);
        fill.lod = lod;
        return rocks->stampSource(evaluator, fill, dParams, {hParams[lod]}, {ref}, stream, stackOrder);
    }

    bool blend(const VoxelLayer& layer, const std::vector<uint8_t>& bytes, uint32_t slot) {
        std::vector<streaming::ContainerChunkView> views;
        if (bytes.size() > maxSectorBytes ||
            streaming::readContainer(bytes.data(), bytes.size(), views) != streaming::ContainerStatus::Ok)
            return false;
        auto found = std::find_if(views.begin(), views.end(),
                                  [slot](const auto& view) { return view.slot == slot; });
        if (found == views.end()) return false;
        const uint32_t index = 0;
        SectorDecodeRequest request{};
        request.hostContainer = bytes.data();
        request.bytes = bytes.size();
        request.poolBase = layerPage;
        request.pageIndices = &index;
        request.count = 1;
        request.chunkMask = 1ull << (found - views.begin());
        if (!decoder.decode(request, stream)) return false;
        const auto& desc = layer.desc();
        cuda->launchKernel(composite, 1, 1, 1, SVO_PAGE_DIM, SVO_PAGE_DIM, 1, stream,
                           target(), 0u, layerPage, SVO_PAGE_DIM, uint32_t(desc.blend),
                           desc.blendRadius, kDensityBandVoxels * coarseWorldStep(world.getVoxelSizeX(), lod));
        return true;
    }

    // One file request at a time bounds memory even for a stack of many layers.
    // The registry is inspected on the scene thread. A replacement while a read is
    // pending invalidates the entire transaction, including already generated levels.
    bool compositeLayers() {
        while (layers && layerIndex < layers->size()) {
            const auto& layer = *layers->layers()[layerIndex];
            const auto& key = edits[lod].key;
            const auto* space = layer.cascades().cascade(lod);
            if (!space || !space->isValid()) return fail();
            const auto index = (key.y * space->pageGridZ() + key.z) * space->pageGridX() + key.x;
            const auto sector = space->sectorOf(index);
            const auto slot = space->slotOf(index);
            if (slot >= kPagesPerSector || sector == kInvalidSector) return fail();
            const uint64_t bit = 1ull << slot;
            if (fileJob.valid()) {
                if (fileJob.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
                const auto data = fileJob.get();
                if (data.empty() || !blend(layer, data, slot)) return fail();
            } else if (layer.isFileBacked()) {
                uint64_t offset = 0, mask = 0;
                uint32_t bytes = 0;
                if (layer.file().locate(lod, sector, offset, bytes, mask) && (mask & bit)) {
                    if (!bytes || bytes > maxSectorBytes) return fail();
                    fileJob = std::async(std::launch::async, readSector, layer.filePath(), offset, bytes);
                    return false;
                }
            } else if (layer.store().occupancyOf(lod, sector) & bit) {
                std::vector<uint8_t> bytes;
                if (!layer.pool().copyDurable(makeSectorKey(lod, sector), bytes) ||
                    !blend(layer, bytes, slot)) return fail();
            }
            ++layerIndex;
        }
        return true;
    }

    bool launchDab() {
        auto& current = queue.front();
        auto& dab = current.dab;
        auto& key = current.key;
        auto& origin = world.worldMin;
        uint32_t op = uint32_t(dab.op);
        float step = world.getVoxelSizeX(), band = kDensityBandVoxels * step;
        void* args[] = {&scratch, &dChanged, &op, &key.x, &key.y, &key.z,
                        &origin.x, &origin.y, &origin.z, &step, &band,
                        &dab.centre.x, &dab.centre.y, &dab.centre.z, &dab.radius, &dab.strength,
                        &dab.planeNormal.x, &dab.planeNormal.y, &dab.planeNormal.z, &dab.planeOffset};
        return cuMemsetD32Async(dChanged, 0, 1, stream) == CUDA_SUCCESS &&
               cuLaunchKernel(brush, SVO_PAGE_BYTES / 256, 1, 1, 256, 1, 1, 0, stream, args, nullptr) == CUDA_SUCCESS &&
               cuMemcpyDtoHAsync(hChanged, dChanged, sizeof(uint32_t), stream) == CUDA_SUCCESS &&
               cuMemcpyDtoHAsync(host, scratch, pageBytes, stream) == CUDA_SUCCESS &&
               cuEventRecord(ready, stream) == CUDA_SUCCESS;
    }

    // The working slot is private until the provider accepts all levels. LRU
    // eviction therefore only ever reclaims data with another committed copy.
    bool fetch() {
        auto key = queue.front().key;
        if (!lod) {
            sourceVersion = rocks->m_contentVersion;
            treeVersion = rocks->csgTree().version();
            layerVersion = layerGeneration();
        }
        for (; lod < config.cascadeCount; ++lod) {
            const VoxelChunkKey unit{lod, key.x >> lod, key.y >> lod, key.z >> lod};
            auto& e = edits[lod];
            e = {unit, page(lod), 0};
            if (!lod) {
                const uint64_t revision = provider->revision(unit);
                const auto hit = std::find_if(slots.begin(), slots.end(), [&](const Slot& s) {
                    return revision && s.key == unit && s.revision == revision;
                });
                if (hit != slots.end()) {
                    e.expectedRevision = revision;
                    if (cuMemcpyDtoDAsync(scratch, pool + pageBytes * (hit - slots.begin()),
                                          pageBytes, stream) != CUDA_SUCCESS) return fail();
                    ++stats.gpuHits;
                    continue;
                }
            }
            const auto status = provider->read(unit, page(lod), &e.expectedRevision);
            if (status == VoxelRead::Pending) return false;
            if (status == VoxelRead::Failed) return fail();
            if (status == VoxelRead::Ready && !lod) {
                if (cuMemcpyHtoDAsync(scratch, host, pageBytes, stream) != CUDA_SUCCESS) return fail();
                ++stats.uploads;
            }
        }
        lod = 0;
        phase = Phase::Generate;
        return true;
    }

    bool stale() const {
        if (sourceVersion != rocks->m_contentVersion || treeVersion != rocks->csgTree().version() ||
            layerVersion != layerGeneration()) return true;
        for (uint32_t i = 0; i < config.cascadeCount; ++i)
            if (provider->revision(edits[i].key) != edits[i].expectedRevision) return true;
        return false;
    }

    void advance() {
        if (!queue.front().advance()) queue.pop_front();
        stats.queueDepth = static_cast<uint32_t>(queue.size());
        stats.dirtyChunks = 0;
        lod = 0;
        phase = Phase::Fetch;
    }

    void remember(VoxelChunkKey key, uint64_t revision) {
        auto it = std::find_if(slots.begin(), slots.end(), [&](const Slot& s) {
            return s.key == key && s.revision;
        });
        if (it == slots.end()) {
            it = std::min_element(slots.begin(), slots.end(),
                                  [](const Slot& a, const Slot& b) { return a.lastEdit < b.lastEdit; });
            if (it->revision) ++stats.evictions;
            else ++stats.residentChunks;
        }
        *it = {key, revision, stats.chunksMutated};
        if (cuMemcpyDtoDAsync(pool + pageBytes * (it - slots.begin()), scratch, pageBytes, stream)
                != CUDA_SUCCESS) {
            *it = {};
            --stats.residentChunks;
            ++stats.errors;
        }
    }

    bool step() {
        if (phase == Phase::Failed || queue.empty()) return false;
        if (phase == Phase::Fetch && !fetch()) return false;
        if (phase == Phase::Layers && stale()) {
            if (fileJob.valid()) {
                if (fileJob.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
                fileJob.get();
            }
            // Even discarded transfers retain ownership of pinned staging until the fence.
            if (cuEventRecord(ready, stream) != CUDA_SUCCESS) return fail();
            phase = Phase::Readback;
        }
        if (phase == Phase::Generate || phase == Phase::Layers) {
            for (; lod < config.cascadeCount; ++lod) {
                if (edits[lod].expectedRevision) continue;
                if (phase == Phase::Generate) {
                    if (!generate()) return fail();
                    ++stats.regenerated;
                    layerIndex = 0;
                    phase = Phase::Layers;
                }
                if (!compositeLayers()) return false;
                if (lod) {
                    if (cuMemcpyDtoHAsync(page(lod), target(), pageBytes, stream) != CUDA_SUCCESS)
                        return fail();
                    ++stats.readbacks;
                }
                phase = Phase::Generate;
            }
            if (!launchDab()) return fail();
            phase = Phase::Readback;
            ++stats.readbacks;
            stats.dirtyChunks = 1;
        }
        if (phase == Phase::Readback) {
            const auto result = cuEventQuery(ready);
            if (result == CUDA_ERROR_NOT_READY) return false;
            if (result != CUDA_SUCCESS) return fail();
            if (stale()) {
                ++stats.staleResults;
                stats.dirtyChunks = 0;
                phase = Phase::Fetch;
                lod = 0;
                return false;
            }
            if (!*hChanged) { advance(); return true; }
            for (uint32_t level = 1; level < config.cascadeCount; ++level)
                VoxelDataProvider::filterChild(edits[level-1].key, page(level-1), page(level));
            phase = Phase::Commit;
        }
        if (phase == Phase::Commit) {
            uint64_t revision = 0;
            if (stale() || !provider->commitBatch(edits.data(), config.cascadeCount, &revision)) {
                if (stale()) {
                    ++stats.staleResults;
                    stats.dirtyChunks = 0;
                    phase = Phase::Fetch;
                    lod = 0;
                } else ++stats.backpressure;
                return false;
            }
            const auto key = queue.front().key;
            ++stats.chunksMutated;
            remember(key, revision);
            advance();
            const uint32_t index = (key.y * world.gridZ + key.z) * world.gridX + key.x;
            if (changed) changed({ChunkRef{key.x, key.y, key.z, index}});
            return true;
        }
        return false;
    }
};

AutonomousBrushManager::AutonomousBrushManager() : m(std::make_unique<Impl>()) {}
AutonomousBrushManager::~AutonomousBrushManager() { destroy(); }

bool AutonomousBrushManager::initialize(CudaManager* cuda, SvoManager* svo, RockModifierSystem* rocks,
                                        VoxelDataProvider* provider, const AutonomousBrushConfig& config) {
    if (m->cuda || !cuda || !cuda->isAvailable() || !svo || !rocks || !rocks->isReady() ||
        !provider || !config.maxScratchChunks || !config.maxQueuedDabs || !config.maxChunksPerUpdate ||
        !config.cascadeCount || config.cascadeCount > SVO_MAX_LODS) return false;
    const auto world = svo->getWorldConfig();
    if (!world.gridX || !world.gridY || !world.gridZ || world.gridX > 65536 ||
        world.gridY > 65536 || world.gridZ > 65536 ||
        uint64_t(world.gridX) * world.gridY * world.gridZ > UINT32_MAX ||
        !(world.getVoxelSizeX() > 0)) return false;
    m->world = world;
    m->cuda = cuda;
    m->rocks = rocks;
    m->provider = provider;
    m->config = config;
    m->brush = cuda->getKernel(cuda->loadFatbin("shaders/rock.ptx"), "brush_density_kernel");
    m->composite = cuda->getKernel(cuda->loadFatbin("shaders/composite.ptx"), "composite_layer_kernel");

    const size_t bytes = pageBytes * (size_t(config.maxScratchChunks) + config.cascadeCount + 1)
                       + sizeof(RockChunkParams) + sizeof(uint32_t);
    const size_t staging = config.cascadeCount * (pageBytes + sizeof(RockChunkParams)) + sizeof(uint32_t);
    if (!m->brush || !m->composite ||
        cuStreamCreate(&m->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
        cuEventCreate(&m->ready, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS ||
        cuMemAlloc(&m->pool, bytes) != CUDA_SUCCESS ||
        cuMemAllocHost(reinterpret_cast<void**>(&m->host), staging) != CUDA_SUCCESS ||
        !m->evaluator.initialize(cuda, svo) || !m->evaluator.reserveSinglePage() ||
        !m->decoder.initialize(cuda) || !m->decoder.reserveTransfer(maxSectorBytes)) {
        destroy();
        return false;
    }
    m->scratch = m->pool + pageBytes * config.maxScratchChunks;
    m->layerPage = m->scratch + pageBytes * config.cascadeCount;
    m->dParams = m->layerPage + pageBytes;
    m->dChanged = m->dParams + sizeof(RockChunkParams);
    m->hParams = reinterpret_cast<RockChunkParams*>(m->page(config.cascadeCount));
    m->hChanged = reinterpret_cast<uint32_t*>(m->hParams + config.cascadeCount);
    m->slots.resize(config.maxScratchChunks);
    m->stats.allocatedBytes = bytes + m->evaluator.allocatedBytes() + m->decoder.transferBytes();
    m->stats.pinnedBytes = staging + m->decoder.pinnedBytes();
    return true;
}

void AutonomousBrushManager::destroy() {
    if (!m || !m->cuda) return;
    cancelStroke();
    if (!m->queue.empty() && !flushPending())
        LOG_ERROR("[Brush] {} uncommitted dab(s) cancelled on shutdown", m->queue.size());
    if (m->fileJob.valid()) m->fileJob.wait();
    if (m->stream) CUDA_CHECK(cuStreamSynchronize(m->stream));
    m->evaluator.destroy();
    m->decoder.destroy();
    if (m->ready) cuEventDestroy(m->ready);
    if (m->pool) cuMemFree(m->pool);
    if (m->host) cuMemFreeHost(m->host);
    if (m->stream) cuStreamDestroy(m->stream);
    m = std::make_unique<Impl>();
}

bool AutonomousBrushManager::isReady() const { return m->cuda && m->phase != Phase::Failed; }
void AutonomousBrushManager::setLayerRegistry(VoxelLayerRegistry* layers) { m->layers = layers; }
void AutonomousBrushManager::setChunksChangedCallback(ChunksChangedFn fn) { m->changed = std::move(fn); }
const AutonomousBrushStats& AutonomousBrushManager::stats() const { return m->stats; }
bool AutonomousBrushManager::strokeOpen() const { return m->open; }

BrushChunkBox AutonomousBrushManager::boxOf(const BrushDab& dab) const {
    BrushChunkBox box;
    if (!isReady() || !(dab.radius > 0) || !std::isfinite(dab.radius)) return box;
    const auto& w = m->world;
    const float step = w.getVoxelSizeX();
    const double extent = double(dab.radius) + (dab.op == BrushOp::Flatten ? 0 : kDensityBandVoxels * step);
    auto range = [&](double value, double origin, int32_t count, int32_t& lo, int32_t& hi) {
        if (!std::isfinite(value)) return false;
        const double size = SVO_PAGE_DIM * step;
        lo = int32_t(std::clamp(std::floor((value - origin - extent) / size), 0., double(count)));
        hi = int32_t(std::clamp(std::floor((value - origin + extent) / size), -1., double(count - 1)));
        return lo <= hi;
    };
    if (!range(dab.centre.x, w.worldMin.x, w.gridX, box.minCx, box.maxCx) ||
        !range(dab.centre.y, w.worldMin.y, w.gridY, box.minCy, box.maxCy) ||
        !range(dab.centre.z, w.worldMin.z, w.gridZ, box.minCz, box.maxCz)) return {};
    return box;
}

bool AutonomousBrushManager::beginStroke(const BrushChunkBox& box) {
    if (!isReady() || m->open || box.empty()) return false;
    m->stroke = box;
    m->open = true;
    return true;
}

bool AutonomousBrushManager::applyDab(const BrushDab& input) {
    const auto box = boxOf(input);
    if (box.empty() || !(input.strength > 0 && input.strength <= 1) ||
        (input.op != BrushOp::Add && input.op != BrushOp::Subtract && input.op != BrushOp::Flatten))
        return false;
    if (m->open && (!m->stroke.contains(box.minCx, box.minCy, box.minCz) ||
                    !m->stroke.contains(box.maxCx, box.maxCy, box.maxCz))) return false;
    if (m->queue.size() + m->staged.size() >= m->config.maxQueuedDabs) {
        ++m->stats.backpressure;
        return false;
    }
    auto dab = input;
    if (dab.op == BrushOp::Flatten) {
        auto& n = dab.planeNormal;
        const auto length = std::sqrt(n.x*n.x + n.y*n.y + n.z*n.z);
        if (!(length > 0) || !std::isfinite(length) || !std::isfinite(dab.planeOffset)) return false;
        n.x /= length; n.y /= length; n.z /= length;
    }
    DabCursor cursor{dab, box, {0, box.minCx, box.minCy, box.minCz}};
    if (m->open) m->staged.push_back(cursor);
    else {
        m->queue.push_back(cursor);
        ++m->stats.strokes;
        ++m->stats.dabs;
        m->stats.queueDepth = static_cast<uint32_t>(m->queue.size());
    }
    return true;
}

bool AutonomousBrushManager::endStroke() {
    if (!isReady() || !m->open) return false;
    m->queue.insert(m->queue.end(), m->staged.begin(), m->staged.end());
    m->stats.dabs += m->staged.size();
    m->stats.queueDepth = static_cast<uint32_t>(m->queue.size());
    ++m->stats.strokes;
    m->staged.clear();
    m->open = false;
    return true;
}

void AutonomousBrushManager::cancelStroke() {
    m->staged.clear();
    m->open = false;
}

void AutonomousBrushManager::update() {
    if (!isReady() || m->queue.empty()) return;
    const auto start = Clock::now();
    for (uint32_t i = 0; i < m->config.maxChunksPerUpdate; ++i)
        if (!m->step()) break;
    const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start);
    m->stats.updateMicros += micros.count();
    m->stats.peakUpdateMicros = std::max(m->stats.peakUpdateMicros, uint64_t(micros.count()));
}

bool AutonomousBrushManager::flushPending() {
    if (!isReady() || m->open) return false;
    auto lastProgress = Clock::now();
    while (!m->queue.empty()) {
        if (m->step()) lastProgress = Clock::now();
        else {
            // Unavailable storage, an impossible budget or permanent GPU error must
            // fail the save without losing the outstanding transaction.
            if (!isReady() || Clock::now() - lastProgress > std::chrono::seconds(10)) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return m->provider->flush();
}

bool AutonomousBrushManager::reset() {
    if (m->open || !m->queue.empty()) return false;
    std::fill(m->slots.begin(), m->slots.end(), Slot{});
    m->stats.residentChunks = 0;
    return true;
}
}
