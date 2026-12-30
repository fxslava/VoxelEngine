#include "editor/collisionEmitter.h"
#include "core/resourceTrace.h"

#include <d3d12.h>
#include <d3dcompiler.h>
#include <wrl/client.h>
#include <cmath>
#include <cstring>
#include <filesystem>

namespace editor {
    namespace {
        using Microsoft::WRL::ComPtr;
        using Vertex = std::array<float, 3>;
        static_assert(sizeof(Vertex) == 12);
        constexpr UINT capacity = 98304;
        constexpr UINT counter = sizeof(UINT);
        constexpr UINT uploadBytes = counter + ((33*33*33 + 3) & ~3u);
        constexpr UINT outputBytes = counter + capacity * sizeof(Vertex);

        bool buffer(ID3D12Device* device, ComPtr<ID3D12Resource>& resource,
                    D3D12_HEAP_TYPE type, UINT bytes) {
            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = type;
            heap.CreationNodeMask = heap.VisibleNodeMask = 1;
            D3D12_RESOURCE_DESC desc{};
            desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            desc.Width = bytes;
            desc.Height = desc.SampleDesc.Count = desc.DepthOrArraySize = desc.MipLevels = 1;
            desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            if (type == D3D12_HEAP_TYPE_DEFAULT)
                desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            const auto state = type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ :
                               type == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST :
                               D3D12_RESOURCE_STATE_COMMON;
            const bool ok = SUCCEEDED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                state, nullptr, IID_PPV_ARGS(&resource)));
            if (ok) resourceTrace::track(resource.Get(), "Collision");
            return ok;
        }

        // Writable resources belong to one worker. No renderer queue, command allocator,
        // frame fence, descriptor heap, density page or mesh handle is shared.
        class Dx12Emitter final : public CollisionEmitter {
            ComPtr<ID3D12CommandQueue> queue;
            ComPtr<ID3D12CommandAllocator> allocator;
            ComPtr<ID3D12GraphicsCommandList> list;
            ComPtr<ID3D12RootSignature> root;
            ComPtr<ID3D12PipelineState> pipeline;
            ComPtr<ID3D12Resource> upload, output, readback;
            ComPtr<ID3D12Fence> fence;
            UINT64 signal = 0;
            bool failed = false;

            bool begin() {
                return SUCCEEDED(allocator->Reset()) &&
                       SUCCEEDED(list->Reset(allocator.Get(), pipeline.Get()));
            }

            // Only the dedicated worker may wait. A failed submission poisons
            // this emitter so no transient storage gets reused without a fence.
            bool submit() {
                if (FAILED(list->Close())) return false;
                ID3D12CommandList* batch[]{list.Get()};
                queue->ExecuteCommandLists(1, batch);
                ++signal;
                failed = FAILED(queue->Signal(fence.Get(), signal)) ||
                         FAILED(fence->SetEventOnCompletion(signal, nullptr)) ||
                         fence->GetCompletedValue() != signal;
                return !failed;
            }

            bool read(void* destination, UINT bytes) {
                void* data = nullptr;
                const D3D12_RANGE range{0, bytes}, noWrites{};
                if (FAILED(readback->Map(0, &range, &data))) return false;
                std::memcpy(destination, data, bytes);
                readback->Unmap(0, &noWrites);
                return true;
            }

        public:
            bool initialize(ID3D12Device* device, ID3D12CommandQueue* submissions) {
                constexpr auto type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
                queue = submissions;
                if (!device || !queue || queue->GetDesc().Type != type ||
                    FAILED(device->CreateCommandAllocator(type, IID_PPV_ARGS(&allocator))) ||
                    FAILED(device->CreateCommandList(0, type, allocator.Get(), nullptr, IID_PPV_ARGS(&list))) ||
                    FAILED(list->Close()) ||
                    FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))) ||
                    !buffer(device, upload, D3D12_HEAP_TYPE_UPLOAD, uploadBytes) ||
                    !buffer(device, output, D3D12_HEAP_TYPE_DEFAULT, outputBytes) ||
                    !buffer(device, readback, D3D12_HEAP_TYPE_READBACK, outputBytes)) return false;

                D3D12_ROOT_PARAMETER params[3]{};
                params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
                params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
                params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
                params[2].Constants.Num32BitValues = 1;
                D3D12_ROOT_SIGNATURE_DESC signature{};
                signature.NumParameters = 3;
                signature.pParameters = params;
                ComPtr<ID3DBlob> blob, errors;
                if (FAILED(D3D12SerializeRootSignature(&signature, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors)) ||
                    FAILED(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                                        IID_PPV_ARGS(&root)))) return false;
                wchar_t exe[32768];
                const DWORD len = GetModuleFileNameW(nullptr, exe, 32768);
                if (!len || len >= 32768) return false;
                const auto path = std::filesystem::path(exe).parent_path() / L"shaders" / L"collision.hlsl";
                if (FAILED(D3DCompileFromFile(path.c_str(), nullptr, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                        "Emit", "cs_5_1", D3DCOMPILE_ENABLE_STRICTNESS, 0, &blob, &errors))) {
                    if (errors) OutputDebugStringA(static_cast<const char*>(errors->GetBufferPointer()));
                    return false;
                }
                D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
                pso.pRootSignature = root.Get();
                pso.CS = {blob->GetBufferPointer(), blob->GetBufferSize()};
                return SUCCEEDED(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&pipeline)));
            }

            bool emit(const std::array<uint8_t, 33*33*33>& density, std::vector<Vertex>& vertices) override {
                vertices.clear();
                if (failed) return false;
                void* mapped = nullptr;
                const D3D12_RANGE noReads{};
                if (FAILED(upload->Map(0, &noReads, &mapped))) return false;
                auto* bytes = static_cast<uint8_t*>(mapped);
                std::memset(bytes, 0, counter);
                std::memcpy(bytes + counter, density.data(), density.size());
                std::memset(bytes + counter + density.size(), 0, uploadBytes - counter - density.size());
                upload->Unmap(0, nullptr);

                if (!begin()) return false;
                // Buffers decay to COMMON between completed submissions.
                list->CopyBufferRegion(output.Get(), 0, upload.Get(), 0, counter);
                D3D12_RESOURCE_BARRIER barrier{};
                barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                barrier.Transition = {output.Get(), 0, D3D12_RESOURCE_STATE_COPY_DEST,
                                      D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
                list->ResourceBarrier(1, &barrier);
                list->SetComputeRootSignature(root.Get());
                list->SetComputeRootShaderResourceView(0, upload->GetGPUVirtualAddress());
                list->SetComputeRootUnorderedAccessView(1, output->GetGPUVirtualAddress());
                list->SetComputeRoot32BitConstant(2, capacity, 0);
                list->Dispatch(32768 / 256, 1, 1);
                barrier.Transition = {output.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                      D3D12_RESOURCE_STATE_COPY_SOURCE};
                list->ResourceBarrier(1, &barrier);
                list->CopyBufferRegion(readback.Get(), 0, output.Get(), 0, counter);

                // Read the count first. Only the emitted positions cross the bus.
                UINT count = 0;
                if (!submit() || !read(&count, counter) || count > capacity || count % 3) return false;
                if (!count) return true;
                if (!begin()) return false;
                const UINT size = count * UINT(sizeof(Vertex));
                list->CopyBufferRegion(readback.Get(), 0, output.Get(), counter, size);
                if (!submit()) return false;
                vertices.resize(count);
                if (!read(vertices.data(), size)) {
                    vertices.clear();
                    return false;
                }
                for (const auto& v : vertices) for (float f : v) {
                    if (!std::isfinite(f) || f < 0.f || f > 32.f) {
                        vertices.clear();
                        return false;
                    }
                }
                return true;
            }
        };
    }

    std::unique_ptr<CollisionEmitter> makeCollisionEmitter(void* device, ID3D12CommandQueue* submissions) {
        auto emitter = std::make_unique<Dx12Emitter>();
        if (!emitter->initialize(static_cast<ID3D12Device*>(device), submissions)) return {};
        return emitter;
    }
}
