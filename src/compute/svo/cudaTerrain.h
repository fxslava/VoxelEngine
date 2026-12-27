#pragma once
#include "compute/svo/cudaTransferTrace.h"

#include "compute/cudaManager.h"
#include "compute/svo/terrainStore.h"
#include <cstring>

namespace compute::svo {
    struct CudaTerrainStats {
        size_t pinnedBytes = 0, deviceBytes = 0;
        uint64_t uploads = 0, bytes = 0, deferred = 0, failures = 0;
    };

    // One instance per submitting owner. A slot contains a single immutable
    // contributor, never a world directory. Prepare all sources before writing
    // any density, and retain both ends of each DMA through the kernel event.
    template<size_t N = 32>
    class CudaTerrain {
        static_assert(N >= TerrainMaxLayers);
        static constexpr size_t stride = 2 * VoxelDataProvider::pageBytes;
        struct Slot {
            CUevent done = nullptr;
            bool busy = false;
            uint32_t kind = 0, op = 0;
            float bottom = 0;
            size_t bytes = 0;
        };
        std::array<Slot, N> slots{};
        CUdeviceptr device = 0;
        void* host = nullptr;
        CUfunction kernel = nullptr;
        size_t cursor = 0, count = 0;
        CudaTerrainStats counters{};

        bool fault() { ++counters.failures; return false; }
        bool defer() { ++counters.deferred; return false; }

    public:
        CudaTerrain() = default;
        CudaTerrain(const CudaTerrain&) = delete;
        CudaTerrain& operator=(const CudaTerrain&) = delete;

        void destroy() {
            for (auto& s : slots) {
                if (s.busy) traffic::eventSync(traffic::Staging, 601, s.done);
                if (s.done) cuEventDestroy(s.done);
                s = {};
            }
            if (device) cuMemFree(device);
            if (host) cuMemFreeHost(host);
            host = nullptr;
            device = 0;
            kernel = nullptr;
            cursor = count = 0;
            counters = {};
        }

        bool initialize(CudaManager& cuda) {
            if (kernel) return true;
            auto module = cuda.loadFatbin("shaders/composite.ptx");
            auto fn = module ? cuda.getKernel(module, "terrain_layer_kernel") : nullptr;
            if (!fn || cuMemAlloc(&device, N * stride) != CUDA_SUCCESS ||
                cuMemAllocHost(&host, N * stride) != CUDA_SUCCESS) {
                destroy();
                return fault();
            }
            for (auto& s : slots) {
                if (cuEventCreate(&s.done, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
                    destroy();
                    return fault();
                }
            }
            counters.pinnedBytes = counters.deviceBytes = N * stride;
            kernel = fn;
            return true;
        }

        const CudaTerrainStats& stats() const { return counters; }

        bool prepare(CudaManager& cuda, TerrainStore& store, VoxelChunkKey key, uint64_t expected,
                     bool worker = false) {
            count = 0;
            TerrainStack stack;
            const auto result = store.read(key, stack, worker);
            if (result == VoxelRead::Failed || stack.size() > TerrainMaxLayers) return fault();
            if (result == VoxelRead::Pending || store.revision(key) != expected) return defer();
            if (result == VoxelRead::Missing) return true; // removal, recompose base
            if (stack.empty()) return fault();
            if (!initialize(cuda)) return false;
            for (const auto& layer : stack) {
                auto i = (cursor + count) % N;
                auto& s = slots[i];
                if (s.busy) {
                    auto state = traffic::poll(traffic::Staging, 602, s.done);
                    if (state == CUDA_ERROR_NOT_READY) return defer();
                    if (state != CUDA_SUCCESS) return fault();
                    s.busy = false;
                }
                if (!layer) return fault();
                s.kind = uint32_t(layer->desc.kind);
                s.op = uint32_t(layer->desc.op);
                s.bottom = layer->desc.bottom;
                s.bytes = layer->bytes.size();
                if (s.kind > 1 || s.op > 3 || s.bytes != (s.kind ? stride : 4096u))
                    return fault();
                std::memcpy(static_cast<uint8_t*>(host) + i * stride, layer->bytes.data(), s.bytes);
                ++count;
            }
            return true;
        }

        bool apply(CUdeviceptr destination, int32_t cy, float originY, float step, CUstream stream) {
            if (!stream) return fault();
            for (; count; --count) {
                auto& s = slots[cursor];
                auto ptr = device + cursor * stride;
                if (traffic::h2d(traffic::Staging, 603, ptr, static_cast<uint8_t*>(host) + cursor * stride,
                                     s.bytes, stream) != CUDA_SUCCESS) return fault();
                void* args[] = {&destination, &ptr, &s.kind, &s.op, &s.bottom, &cy, &originY, &step};
                auto launch = cuLaunchKernel(kernel, 128, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
                if (cuEventRecord(s.done, stream) != CUDA_SUCCESS) {
                    traffic::streamSync(traffic::Staging, 604, stream); // exceptional recovery before reuse
                    return fault();
                }
                s.busy = true;
                cursor = (cursor + 1) % N;
                if (launch != CUDA_SUCCESS) return fault();
                counters.bytes += s.bytes;
                ++counters.uploads;
            }
            return true;
        }
    };
}
