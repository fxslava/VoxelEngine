#pragma once
/**
 * @file voxelizeTask.h
 * @brief One voxelize pass, on a worker thread, handed back as finished bytes.
 *
 * ============================================================================
 * WHAT CROSSES THE THREAD BOUNDARY, AND WHAT DELIBERATELY DOES NOT
 * ============================================================================
 *
 *   IN   a COPY of the CsgTree, the layer uuid, the world box, the band.
 *   OUT  an OfflineVoxelizeResult: one finished container per sector, in host memory.
 *
 * That is the whole contract, and everything about it was chosen so that no
 * object is touched by two threads:
 *
 *   * THE TREE IS COPIED, not borrowed. `CsgTree` was made a self-contained
 *     value for this (`CsgShapeSnapshot`): before that, compiling a chunk's
 *     program did `registry->try_get<VoxelSphereComponent>(entity)`, so a voxelize pass
 *     that outlived one editor edit would read an `entt` pool through a pointer
 *     the pool had reallocated out from under it. The copy is a few hundred
 *     bytes a node and is taken once.
 *
 *   * THE RESULT IS BYTES, not a store. `SectorBitstreamStore` and
 *     `BitstreamArena` are both documented "not thread-safe", and a `VoxelLayer`
 *     needs the `CudaManager` the main thread owns. So the worker never sees a
 *     layer: it produces containers, `poll()` hands them over, and the main
 *     thread creates the layer and calls `installVoxelize()`.
 *
 *   * THE VOXELIZER IS BORROWED AND IS THE WORKER'S ALONE for the duration.
 *     `OfflineVoxelizer` owns a scratch pool, an evaluator, an encoder and a
 *     stream, none of which is shared with the tick -- so "borrowed by one
 *     thread at a time" is the only rule, and `start()` refuses a second task.
 *
 * ============================================================================
 * ⚠️ THE CUDA CONTEXT IS NOT INHERITED BY A NEW THREAD
 * ============================================================================
 *
 * The driver API binds a context to a THREAD, not to a process. A worker that
 * never calls `cuCtxSetCurrent()` has no current context and every call it makes
 * returns `CUDA_ERROR_INVALID_CONTEXT` -- which surfaces as a voxelize pass that produces
 * nothing, logs an encoder failure, and looks like a codec bug. `run()` binds it
 * first and before anything else.
 *
 * ============================================================================
 * ⚠️ THE DESTRUCTOR JOINS, AND NOTHING MAY OUTLIVE IT
 * ============================================================================
 *
 * The worker holds a raw `OfflineVoxelizer*` and a `CudaManager*`. If the editor
 * tore those down while a voxelize pass ran, the worker would launch kernels into a
 * destroyed context. So `~VoxelizeTask` cancels and joins, and the owner must
 * declare this member BEFORE the voxelizer it borrows -- destruction runs in
 * reverse declaration order, which makes the ordering a property of the class
 * layout rather than of somebody remembering to call `cancel()` in `shutdown()`.
 */

#include "compute/cudaManager.h"
#include "compute/svo/csgTree.h"
#include "compute/svo/offlineVoxelizer.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>

namespace compute::svo {

    /**
     * @brief A single background voxelize pass.
     *
     * Not a pool and not a queue: one at a time, because the thing it produces is
     * a layer the user asked for and because two concurrent passes would need two
     * `OfflineVoxelizer`s and 4 MiB of scratch to serve a button nobody presses
     * twice.
     */
    class VoxelizeTask {
    public:
        VoxelizeTask() = default;
        ~VoxelizeTask() { cancelAndJoin(); }

        VoxelizeTask(const VoxelizeTask&) = delete;
        VoxelizeTask& operator=(const VoxelizeTask&) = delete;

        /**
         * @brief Copies the tree and starts the pass.
         *
         * @param voxelizer borrowed for the length of the pass, and MUST NOT be
         *        used by anyone else meanwhile. It outlives this only because the
         *        destructor joins -- see the header.
         * @param tree      COPIED. Take it on the tick thread, from the live
         *        registry, immediately before this call.
         *
         * @return false when a pass is already running, the voxelizer is not
         *         ready, or the request names no layer.
         */
        bool start(CudaManager* cuda, OfflineVoxelizer* voxelizer, const CsgTree& tree,
                   uint64_t layerUuid, const WorldBounds& bounds,
                   uint32_t maxLod = SVO_MAX_LODS, float bandMetres = 0.0f,
                   VoxelStorageMode storage = VoxelStorageMode::Compressed);

        /// True between a successful start() and the poll() that collects it.
        bool isRunning() const { return m_state.load(std::memory_order_acquire) != State::Idle; }

        /// True once the worker has finished, whether it succeeded or not. The
        /// next poll() will return true.
        bool isFinished() const { return m_state.load(std::memory_order_acquire) == State::Done; }

        /**
         * @brief Collects a finished pass, joining the worker.
         *
         * @return false while the pass is still running or when none was started,
         *         in which case @p out is untouched.
         *
         * ⚠️ CHECK `out.ok`. A false `ok` means the pass was cancelled or lost a
         * sector, and the result must be discarded rather than installed -- half
         * a layer is indistinguishable from a whole one once it is in a store.
         */
        bool poll(OfflineVoxelizeResult& out);

        /// Asks the pass to stop at the next sector boundary. The task stays
        /// running until poll() collects it; the result will have `ok == false`.
        void cancel() { m_control.cancel.store(true, std::memory_order_relaxed); }

        /// 0..1 over the whole footprint, every cascade included. Safe from the
        /// tick thread while the worker runs -- see VoxelizeControl.
        float progress() const { return m_control.progress(); }

        /// What the pass was started for, or 0. Held so the completion path can
        /// name the layer without the caller keeping a parallel copy -- which is
        /// exactly the bookkeeping that cost shift 24 a whole pass.
        uint64_t layerUuid() const { return m_layerUuid; }

    private:
        enum class State : uint8_t { Idle = 0, Running, Done };

        void cancelAndJoin();
        void run();

        std::thread       m_thread;
        std::atomic<State> m_state{ State::Idle };

        VoxelizeControl m_control;

        /// ⚠️ THE TREE THE WORKER COMPILES AGAINST, OWNED HERE. A `unique_ptr`
        /// rather than a value so that starting a pass does not copy the tree
        /// twice, and so the address handed to the worker cannot move if this
        /// object is itself moved.
        std::unique_ptr<CsgTree> m_tree;

        CudaManager*      m_cuda      = nullptr;
        OfflineVoxelizer* m_voxelizer = nullptr;

        OfflineVoxelizeRequest m_request;
        OfflineVoxelizeResult  m_result;
        uint64_t           m_layerUuid = 0;
    };

} // namespace compute::svo
