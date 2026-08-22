#include "compute/svo/voxelizeTask.h"

#include "core/logger.h"

namespace compute::svo {
    bool VoxelizeTask::start(CudaManager* cuda, OfflineVoxelizer* voxelizer, const CsgTree& tree,
                             uint64_t layerUuid, const WorldBounds& bounds,
                             uint32_t maxLod, float bandMetres, VoxelStorageMode storage) {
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
        if (bounds.isEmpty()) {
            LOG_WARN("[VoxelizeTask] Cannot voxelize layer {:016x}: its influence box is empty.",
                     layerUuid);
            return false;
        }

        if (m_thread.joinable()) m_thread.join();

        m_cuda      = cuda;
        m_voxelizer = voxelizer;
        m_layerUuid = layerUuid;
        m_result    = OfflineVoxelizeResult{};

        m_control.cancel.store(false, std::memory_order_relaxed);
        m_control.pagesDone.store(0, std::memory_order_relaxed);
        m_control.pagesTotal.store(0, std::memory_order_relaxed);

        m_tree = std::make_unique<CsgTree>(tree);

        m_request = OfflineVoxelizeRequest{};
        m_request.tree       = m_tree.get();
        m_request.layerUuid  = layerUuid;
        m_request.bounds     = bounds;
        m_request.maxLod     = maxLod;
        m_request.bandMetres = bandMetres;
        m_request.cls        = BitstreamClass::Voxelized;
        m_request.storage    = storage;

        m_state.store(State::Running, std::memory_order_release);
        m_thread = std::thread([this] { run(); });

        LOG_INFO("[VoxelizeTask] Baking layer {:016x} on a worker thread. The editor stays live "
                 "and the density arena is untouched.", layerUuid);
        return true;
    }

    void VoxelizeTask::run() {
        const CUresult bound = cuCtxSetCurrent(m_cuda->getContext());
        if (bound != CUDA_SUCCESS) {
            LOG_ERROR("[VoxelizeTask] The voxelize thread could not bind the CUDA context ({}); "
                      "layer {:016x} has not been voxelized.", static_cast<int>(bound), m_layerUuid);
            m_result = OfflineVoxelizeResult{};
            m_state.store(State::Done, std::memory_order_release);
            return;
        }

        m_voxelizer->voxelizeLayer(m_request, m_result, &m_control);

        m_state.store(State::Done, std::memory_order_release);
    }

    bool VoxelizeTask::poll(OfflineVoxelizeResult& out) {
        if (m_state.load(std::memory_order_acquire) != State::Done) return false;

        if (m_thread.joinable()) m_thread.join();

        out = std::move(m_result);
        m_result = OfflineVoxelizeResult{};

        m_tree.reset();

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
    }

}
