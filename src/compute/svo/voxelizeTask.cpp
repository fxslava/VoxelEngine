#include "compute/svo/voxelizeTask.h"

#include "core/logger.h"

namespace compute::svo {
    bool VoxelizeTask::start(CudaManager* cuda, OfflineVoxelizer* voxelizer, const CsgTree& tree,
                             const VoxelizeTaskDesc& desc) {
        if (isRunning()) {
            LOG_WARN("[VoxelizeTask] A layer is already baking; refusing to start another. The "
                     "voxelizer owns one scratch pool and one encoder, and two passes would "
                     "interleave inside both.");
            return false;
        }
        if (!cuda || !voxelizer || !voxelizer->isReady()) {
            LOG_ERROR("[VoxelizeTask] Cannot voxelize: no voxelizer.");
            return false;
        }
        if (!desc.sink && !desc.fileLayer) {
            LOG_ERROR("[VoxelizeTask] Cannot voxelize layer {:016x}: no sector sink. The bake "
                      "streams into its layer as it encodes and keeps nothing, so a bake with "
                      "nowhere to write would burn the GPU and produce no density.",
                      desc.layerUuid);
            return false;
        }
        if (desc.bounds.isEmpty()) {
            LOG_WARN("[VoxelizeTask] Cannot voxelize layer {:016x}: its influence box is empty.",
                     desc.layerUuid);
            return false;
        }

        if (m_thread.joinable()) m_thread.join();

        m_cuda      = cuda;
        m_voxelizer = voxelizer;
        m_layerUuid = desc.layerUuid;
        m_result    = OfflineVoxelizeResult{};

        m_progress       = desc.progress ? desc.progress : &m_ownProgress;
        m_reservedPhases = desc.reservedPhases;

        m_control.cancel.store(false, std::memory_order_relaxed);
        m_control.progress       = m_progress;
        m_control.reservedPhases = m_reservedPhases;

        m_tree = std::make_unique<CsgTree>(tree);

        m_request = OfflineVoxelizeRequest{};
        m_request.tree       = m_tree.get();
        m_request.sink       = desc.sink;
        m_request.fileLayer  = desc.fileLayer;
        m_request.layerUuid  = desc.layerUuid;
        m_request.bounds     = desc.bounds;
        m_request.maxLod     = desc.maxLod;
        m_request.bandMetres = desc.bandMetres;
        m_request.cls        = BitstreamClass::Voxelized;
        m_request.storage    = voxelizer->resolveStorage(desc.storage);

        m_progress->begin("Preparing the bake");

        m_state.store(State::Running, std::memory_order_release);
        m_thread = std::thread([this] { run(); });

        LOG_INFO("[VoxelizeTask] Baking layer {:016x} on a worker thread. The editor stays live, "
                 "the density arena is untouched, and every sector is streamed into the layer "
                 "as it is encoded.", desc.layerUuid);
        return true;
    }

    void VoxelizeTask::run() {
        const CUresult bound = cuCtxSetCurrent(m_cuda->getContext());
        if (bound != CUDA_SUCCESS) {
            LOG_ERROR("[VoxelizeTask] The voxelize thread could not bind the CUDA context ({}); "
                      "layer {:016x} has not been voxelized.", static_cast<int>(bound), m_layerUuid);
            m_result = OfflineVoxelizeResult{};
            m_progress->finish(false, "The bake thread could not reach the GPU");
            m_state.store(State::Done, std::memory_order_release);
            return;
        }

        m_voxelizer->voxelizeLayer(m_request, m_result, &m_control);

        if (m_control.cancel.load(std::memory_order_relaxed)) m_result.ok = false;
        if (!m_result.ok) {
            m_progress->finish(false, m_control.cancel.load(std::memory_order_relaxed)
                                          ? "Cancelled"
                                          : "The bake did not complete");
        } else if (m_reservedPhases == 0) {
            m_progress->finish(true, "Baked");
        }

        m_state.store(State::Done, std::memory_order_release);
    }

    bool VoxelizeTask::poll(OfflineVoxelizeResult& out) {
        if (m_state.load(std::memory_order_acquire) != State::Done) return false;

        if (m_thread.joinable()) m_thread.join();

        out = m_result;
        if (m_control.cancel.load(std::memory_order_relaxed)) out.ok = false;
        m_result = OfflineVoxelizeResult{};

        m_tree.reset();

        m_request = OfflineVoxelizeRequest{};

        m_voxelizer = nullptr;
        m_cuda      = nullptr;
        m_state.store(State::Idle, std::memory_order_release);
        return true;
    }

    void VoxelizeTask::cancelAndJoin() {
        cancel();
        if (m_thread.joinable()) m_thread.join();
        m_state.store(State::Idle, std::memory_order_release);
        m_tree.reset();
        m_request = OfflineVoxelizeRequest{};
    }

}
