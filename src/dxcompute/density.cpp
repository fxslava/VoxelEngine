#include "dxcompute/density.h"
#include "compute/svo/csgCompiler.h"
#include "compute/svo/rockContracts.h"
#include "scene/sceneSerializer.h"
#include "scene/uuid.h"

#include <d3dcompiler.h>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <tuple>

namespace dxcompute {
    using namespace compute::svo;
    using Microsoft::WRL::ComPtr;

    namespace {
        struct Job {
            int x, y, z;
            unsigned slot;
            float step;
            unsigned program, layers, layerCount;
        };
        struct Blend {
            unsigned mode;
            float radius;
            unsigned pages[8];
        };
        static_assert(sizeof(Job) == 32 && sizeof(Blend) == 40);
        static_assert(kDensityIsovalue == 127 && kDensityBandVoxels == 2);
        static_assert(kCsgMaxOps == 128 && kCsgMaxStack == 8);

        void check(HRESULT hr, const char* operation, ID3DBlob* errors = nullptr) {
            if (SUCCEEDED(hr)) return;
            std::string message = std::string(operation) + " failed (" + std::to_string(hr) + ")";
            if (errors)
                message.append(static_cast<const char*>(errors->GetBufferPointer()), errors->GetBufferSize());
            throw std::runtime_error(message);
        }

        // All offsets in the command stream, including the eight halo pointers,
        // are byte offsets from the same root SRV. Zero is reserved for absent data.
        unsigned append(std::vector<uint8_t>& bytes, const void* src, size_t count) {
            if (bytes.size() + count > UINT32_MAX) throw std::runtime_error("Density upload overflow");
            const auto offset = static_cast<unsigned>(bytes.size());
            const auto* begin = static_cast<const uint8_t*>(src);
            bytes.insert(bytes.end(), begin, begin + count);
            return offset;
        }
    }

    bool Density::occupied(const Page& p) const {
        if (p.lod >= SVO_MAX_LODS) return false;
        if (!live_.isEmpty() && boundsOverlap(live_, csgCoarseQueryBounds(config_, p.x, p.y, p.z, p.lod)))
            return true;
        for (auto& layer : layers_)
            if (layer->occupied(p)) return true;
        return false;
    }

    void Density::initialize(ID3D12Device* device, const std::filesystem::path& scene) {
        device_ = device;
        if (!core::SceneSerializer::loadFromFile(registry_, scene.string()))
            throw std::runtime_error("Failed to load " + scene.string());
        settings_ = core::SceneSerializer::voxelSettingsOf(registry_);
        config_ = {settings_.worldMin, settings_.worldMax, settings_.gridX, settings_.gridY, settings_.gridZ};
        tree_.rebuild(registry_, csgContextFromSettings(settings_));
        if (tree_.hasCanvasLayer()) throw std::runtime_error("Retired canvas source");
        bounds_ = live_ = tree_.worldBounds();
        layers_.clear();
        const auto dir = scene.parent_path() / (scene.stem().string() + ".layers");
        for (auto entity : registry_.view<core::VoxelLayerComponent>()) {
            const auto uuid = registry_.get<core::UUIDComponent>(entity).value;
            const auto path = dir / (core::uuidToString(uuid) + ".voxel");
            auto layer = std::make_unique<RawLayer>(path, config_, uuid);
            const auto& d = layer->header();
            const auto m = config_.worldMin;
            const float size = SVO_PAGE_DIM * config_.getVoxelSizeX();
            bounds_ = boundsHull(bounds_, {
                {m.x + size*d.minCx, m.y + size*d.minCy, m.z + size*d.minCz},
                {m.x + size*(d.maxCx + 1), m.y + size*(d.maxCy + 1), m.z + size*(d.maxCz + 1)}});
            layers_.push_back(std::move(layer));
        }
        std::sort(layers_.begin(), layers_.end(), [](const auto& a, const auto& b) {
            const auto& x = a->header();
            const auto& y = b->header();
            return std::tie(x.order, x.uuid) < std::tie(y.order, y.uuid);
        });
        if (bounds_.isEmpty()) throw std::runtime_error("No voxel geometry sources in " + scene.string());

        D3D12_ROOT_PARAMETER params[3]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[2].Constants.Num32BitValues = 3;
        D3D12_ROOT_SIGNATURE_DESC desc{};
        desc.NumParameters = 3;
        desc.pParameters = params;
        ComPtr<ID3DBlob> blob, errors;
        auto hr = D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors);
        check(hr, "Density root signature", errors.Get());
        check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                          IID_PPV_ARGS(&root_)), "Create density root signature");
        wchar_t exe[32768];
        const auto length = GetModuleFileNameW(nullptr, exe, 32768);
        if (!length || length >= 32768) throw std::runtime_error("Cannot locate density shader");
        const auto shader = std::filesystem::path(exe).parent_path() / "shaders" / "computeDensity.hlsl";
        const D3D_SHADER_MACRO flags[] = {{"LIVE_CSG", live_.isEmpty() ? "0" : "1"}, {}};
        hr = D3DCompileFromFile(shader.c_str(), flags, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                "Generate", "cs_5_1", D3DCOMPILE_ENABLE_STRICTNESS, 0, &blob, &errors);
        check(hr, "Compile density shader", errors.Get());
        D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = root_.Get();
        pso.CS = {blob->GetBufferPointer(), blob->GetBufferSize()};
        check(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&pipeline_)), "Density pipeline");
    }

    void Density::record(ID3D12GraphicsCommandList* list, const std::vector<Page>& batch,
                         unsigned frameIndex, ID3D12Resource* density) {
        if (batch.empty()) return;
        if (frameIndex >= 3 || batch.size() > 65535) throw std::invalid_argument("Invalid density batch");
        std::vector<uint8_t> bytes(sizeof(Job) * batch.size());
        std::unordered_map<const uint8_t*, unsigned> uploaded;
        std::vector<Blend> blends;
        for (size_t n = 0; n != batch.size(); ++n) {
            const auto& p = batch[n];
            if (p.lod >= SVO_MAX_LODS) throw std::invalid_argument("Invalid density cascade");
            const float step = coarseWorldStep(config_.getVoxelSizeX(), p.lod);
            Job job{p.x, p.y, p.z, p.slot, step, 0, 0, 0};
            if (!live_.isEmpty()) {
                auto program = compileCsgProgram(tree_, csgCoarseQueryBounds(config_, p.x, p.y, p.z, p.lod));
                if (program.overflowed) throw std::runtime_error("Page exceeds DX12 CSG program limits");
                if (!program.isBaseOnly && !program.isEmpty)
                    job.program = append(bytes, &program.program, program.program.header.programBytes);
            }
            blends.clear();
            for (auto& layer : layers_) {
                const auto& header = layer->header();
                Blend blend{static_cast<unsigned>(header.blend), header.blendRadius, {}};
                bool any = false;
                for (unsigned h = 0; h != 8; ++h) {
                    const auto* src = layer->data(p, h);
                    if (!src) continue;
                    auto [it, inserted] = uploaded.try_emplace(src, 0);
                    if (inserted) it->second = append(bytes, src, SVO_PAGE_BYTES);
                    blend.pages[h] = it->second;
                    any = true;
                }
                if (any) blends.push_back(blend);
            }
            if (!blends.empty()) {
                job.layers = append(bytes, blends.data(), blends.size() * sizeof(Blend));
                job.layerCount = static_cast<unsigned>(blends.size());
            }
            std::memcpy(bytes.data() + n * sizeof(Job), &job, sizeof(job));
        }

        auto& upload = uploads_[frameIndex];
        if (!upload || upload->GetDesc().Width < bytes.size()) {
            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = D3D12_HEAP_TYPE_UPLOAD;
            heap.CreationNodeMask = heap.VisibleNodeMask = 1;
            D3D12_RESOURCE_DESC desc{};
            desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
            desc.Width = (bytes.size() + 65535ull) & ~65535ull;
            desc.Height = desc.SampleDesc.Count = desc.DepthOrArraySize = desc.MipLevels = 1;
            desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
            check(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&upload)), "Density upload");
            upload->SetName(L"CSG programs and RAW voxel pages");
        }
        D3D12_RANGE noReads{};
        void* mapped;
        check(upload->Map(0, &noReads, &mapped), "Map density upload");
        std::memcpy(mapped, bytes.data(), bytes.size());
        const D3D12_RANGE written{0, bytes.size()};
        upload->Unmap(0, &written);
        list->SetComputeRootSignature(root_.Get());
        list->SetPipelineState(pipeline_.Get());
        list->SetComputeRootShaderResourceView(0, upload->GetGPUVirtualAddress());
        list->SetComputeRootUnorderedAccessView(1, density->GetGPUVirtualAddress());
        list->SetComputeRoot32BitConstants(2, 3, &config_.worldMin, 0);
        list->Dispatch((33*33*33 + 127) / 128, static_cast<unsigned>(batch.size()), 1);
    }
}
