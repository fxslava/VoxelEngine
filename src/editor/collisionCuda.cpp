#include "editor/collisionEmitter.h"
#include "compute/cudaManager.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

namespace editor {
    namespace {
        // Use the exact packed cases supplied to the DX12 polygonizer.
        struct uint2 {
            uint32_t x, y;
            constexpr uint2(uint32_t a, uint32_t b) : x(a), y(b) {}
        };
        #include "shaders/mcCases.hlsli"

        using Position = std::array<float, 3>;
        using Samples = std::array<uint8_t, 33 * 33 * 33>;
        static_assert(sizeof(Position) == 12 && sizeof(uint2) == 8);
        constexpr unsigned capacity = 98304;
        constexpr size_t countOffset = sizeof(cases);
        constexpr size_t outputOffset = countOffset + sizeof(unsigned);
        constexpr size_t inputOffset = outputOffset + capacity * sizeof(Position);
        constexpr size_t scratchBytes = inputOffset + sizeof(Samples);

        struct CurrentContext {
            bool active;
            explicit CurrentContext(CUcontext context)
                : active(context && cuCtxPushCurrent(context) == CUDA_SUCCESS) {}
            ~CurrentContext() {
                if (active) {
                    CUcontext previous;
                    cuCtxPopCurrent(&previous);
                }
            }
        };

        // One slot per collision worker. Only that worker performs event waits.
        class CudaEmitter final : public CollisionEmitter {
            CUcontext context = nullptr;
            CUfunction kernel = nullptr;
            CUstream stream = nullptr;
            CUevent done = nullptr;
            CUdeviceptr scratch = 0;
            void* staging = nullptr;
            bool failed = false;

            bool readback(size_t offset, size_t bytes) {
                return cuMemcpyDtoHAsync(static_cast<uint8_t*>(staging) + offset,
                                         scratch + offset, bytes, stream) == CUDA_SUCCESS &&
                       cuEventRecord(done, stream) == CUDA_SUCCESS &&
                       cuEventSynchronize(done) == CUDA_SUCCESS;
            }

        public:
            bool initialize(CudaManager& manager) {
                context = manager.getContext();
                CurrentContext current(context);
                if (!current.active) return false;
                kernel = manager.getKernel(manager.loadFatbin("shaders/collision.ptx"), "collision_emit");
                if (!kernel || cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
                    cuEventCreate(&done, CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS ||
                    cuMemAlloc(&scratch, scratchBytes) != CUDA_SUCCESS ||
                    cuMemAllocHost(&staging, scratchBytes) != CUDA_SUCCESS) return false;

                std::memcpy(staging, cases, sizeof(cases));
                return cuMemcpyHtoDAsync(scratch, staging, sizeof(cases), stream) == CUDA_SUCCESS;
            }

            ~CudaEmitter() override {
                CurrentContext current(context);
                if (!current.active) return;
                // Also drain a partial submission on a driver failure.
                if (stream) cuStreamSynchronize(stream);
                if (done) cuEventDestroy(done);
                if (staging) cuMemFreeHost(staging);
                if (scratch) cuMemFree(scratch);
                if (stream) cuStreamDestroy(stream);
            }

            bool emit(const Samples& density, std::vector<Position>& vertices) override {
                vertices.clear();
                CurrentContext current(context);
                if (failed || !current.active) return false;
                auto* host = static_cast<uint8_t*>(staging);
                std::memcpy(host + inputOffset, density.data(), sizeof(density));
                CUdeviceptr input = scratch + inputOffset, count = scratch + countOffset;
                CUdeviceptr output = scratch + outputOffset;
                unsigned limit = capacity;
                void* args[] = {&input, &scratch, &count, &output, &limit};
                // Poison the slot if a submission fails before completion. A
                // subsequent job must never overwrite in-flight pinned memory.
                failed = true;
                if (cuMemcpyHtoDAsync(input, host + inputOffset, sizeof(density), stream) != CUDA_SUCCESS ||
                    cuMemsetD32Async(count, 0, 1, stream) != CUDA_SUCCESS ||
                    cuLaunchKernel(kernel, 128,1,1, 256,1,1, 0,stream,args,nullptr) != CUDA_SUCCESS ||
                    !readback(countOffset, sizeof(unsigned))) return false;

                unsigned n;
                std::memcpy(&n, host + countOffset, sizeof(n));
                if (n > capacity || n % 3 != 0) {
                    failed = false;
                    return false;
                }
                if (n && !readback(outputOffset, n * sizeof(Position))) return false;
                failed = false;
                vertices.resize(n);
                if (n) std::memcpy(vertices.data(), host + outputOffset, n * sizeof(Position));
                for (const auto& vertex : vertices) {
                    for (float v : vertex) {
                        if (!(v >= 0 && v <= 32)) {
                            vertices.clear();
                            return false;
                        }
                    }
                }
                return true;
            }
        };
    }

    std::unique_ptr<CollisionEmitter> makeCollisionEmitter(void* device) {
        auto emitter = std::make_unique<CudaEmitter>();
        if (!device || !emitter->initialize(*static_cast<CudaManager*>(device))) return {};
        return emitter;
    }
}
