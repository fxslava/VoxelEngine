#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/offlineVoxelizer.h"
#include "core/asyncProgress.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>

namespace compute::svo {
    struct VoxelizeTaskDesc {
        uint64_t layerUuid = 0;

        WorldBounds bounds;

        uint32_t maxLod = SVO_MAX_LODS;

        float bandMetres = 0.0f;

        VoxelStorageMode storage = VoxelStorageMode::Inherit;

        SectorSink sink;

        core::AsyncProgress* progress = nullptr;

        uint32_t reservedPhases = 0;

        // Exclusive, unpublished target. Caller owns it through poll/cancelAndJoin.
        VoxelLayer* fileLayer = nullptr;
    };

    class VoxelizeTask {
    public:
        VoxelizeTask() = default;
        ~VoxelizeTask() { cancelAndJoin(); }

        VoxelizeTask(const VoxelizeTask&) = delete;
        VoxelizeTask& operator=(const VoxelizeTask&) = delete;

        bool start(CudaManager* cuda, OfflineVoxelizer* voxelizer, const CsgTree& tree,
                   const VoxelizeTaskDesc& desc);

        bool isRunning() const { return m_state.load(std::memory_order_acquire) != State::Idle; }

        bool isFinished() const { return m_state.load(std::memory_order_acquire) == State::Done; }

        bool poll(OfflineVoxelizeResult& out);

        void cancel() { m_control.cancel.store(true, std::memory_order_relaxed); }

        void cancelAndJoin();

        const core::AsyncProgress& progress() const { return *m_progress; }

        float fraction() const { return m_progress->fraction(); }

        uint64_t layerUuid() const { return m_layerUuid; }

    private:
        enum class State : uint8_t { Idle = 0, Running, Done };

        void run();

        std::thread       m_thread;
        std::atomic<State> m_state{ State::Idle };

        VoxelizeControl m_control;

        core::AsyncProgress  m_ownProgress;
        core::AsyncProgress* m_progress = &m_ownProgress;

        uint32_t m_reservedPhases = 0;

        std::unique_ptr<CsgTree> m_tree;

        CudaManager*      m_cuda      = nullptr;
        OfflineVoxelizer* m_voxelizer = nullptr;

        OfflineVoxelizeRequest m_request;
        OfflineVoxelizeResult  m_result;
        uint64_t           m_layerUuid = 0;
    };

}
