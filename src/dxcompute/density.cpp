#include "dxcompute/density.h"
#include "compute/svo/csgCompiler.h"
#include "compute/svo/rockContracts.h"
#include "core/logger.h"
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
        static_assert(Density::MaxPrimitives == kCsgMaxLeaves);

        std::string checkSources(const entt::registry& scene, const core::GlobalVoxelSettings& settings) {
            if (!scene.view<const core::VoxelLayerComponent>().empty())
                return "The DX12 procedural editor cannot open stored or canvas voxel layers";
            if (!settings.heightmapUri.empty() || !scene.view<const core::VoxelHeightmapComponent>().empty())
                return "The DX12 procedural editor does not support heightmaps";
            if (!scene.view<const core::MeshAssetComponent>().empty())
                return "The DX12 procedural editor does not support mesh assets";
            if (const auto* sculpt = scene.ctx().find<core::SculptLayerData>(); sculpt && !sculpt->deltas.empty())
                return "The DX12 procedural editor does not support sculpt data";
            if (!settings.gridX || !settings.gridY || !settings.gridZ ||
                !(settings.worldMax.x > settings.worldMin.x) ||
                !(settings.worldMax.y > settings.worldMin.y) ||
                !(settings.worldMax.z > settings.worldMin.z))
                return "Invalid voxel grid or world dimensions";
            if (scene.view<const core::VoxelNodeComponent>().size() > Density::MaxNodes)
                return "DX12 live CSG supports up to 128 nodes";

            const auto unbound = [&scene](auto component) {
                for (auto e : scene.view<const decltype(component)>())
                    if (!scene.all_of<core::VoxelNodeComponent>(e)) return true;
                return false;
            };
            if (unbound(core::VoxelSphereComponent{}) || unbound(core::VoxelRockComponent{}) ||
                unbound(core::VoxelCaveComponent{}) || unbound(core::VoxelBoxComponent{}) ||
                unbound(core::VoxelCylinderComponent{}) || unbound(core::VoxelCapsuleComponent{}))
                return "A legacy modifier has no CSG node. Convert the scene to procedural layers first";
            return {};
        }

        std::string checkProgram(const CsgTree& tree) {
            if (!tree.rejected().empty()) return "Invalid or excessively deep CSG hierarchy";
            unsigned primitives = 0;
            for (const auto& node : tree.nodes()) {
                if (node.isPrimitive && ++primitives > Density::MaxPrimitives)
                    return "DX12 live CSG supports up to 32 primitives";
                // The tree drops duplicate claims and self-cycles when assigning
                // parents. Never feed an excluded edge to the recursive compiler.
                for (auto child : {node.operandA, node.operandB, node.layerContent})
                    if (child && tree.parentOf(child) != node.uuid)
                        return "Invalid child reference in CSG hierarchy";
                if (node.operandA && node.operandA == node.operandB)
                    return "A CSG operand cannot occupy both slots";
            }
            if (compileCsgProgram(tree, tree.worldBounds()).overflowed)
                return "CSG expression exceeds the eight-slot evaluation stack. Reduce right-nested subtractions";
            return {};
        }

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

    static VoxelChunkKey haloKey(const Page& p, int h) {
        return {p.lod, p.x + (h & 1), p.y + ((h >> 2) & 1), p.z + ((h >> 1) & 1)};
    }

    uint64_t Density::revision(const Page& p) const {
        uint64_t newest = 0;
        if (edits_) for (int h = 0; h < 8; ++h)
            newest = std::max(newest, edits_->revision(haloKey(p,h)));
        return newest;
    }

    bool Density::stage(const Page& p, uint64_t& revision, bool includeHalo) {
        revision = 0;
        if (!edits_) return true;
        const auto start = edits_->generation();
        Snapshot snapshot;
        bool pending = false;
        for (int h = 0; h < (includeHalo ? 8 : 1); ++h) {
            const auto key = haloKey(p,h);
            if (!edits_->contains(key)) continue;
            snapshot.bytes[h].resize(SVO_PAGE_BYTES);
            uint64_t version = 0;
            if (edits_->read(key, snapshot.bytes[h].data(), &version) != VoxelRead::Ready)
                pending = true;
            revision = std::max(revision, version);
        }
        // Never mix two commits along a shared edge.
        if (pending || start != edits_->generation()) return false;
        if (revision) staged_[p.slot] = std::move(snapshot);
        return true;
    }

    bool Density::occupied(const Page& p) const {
        if (p.lod >= SVO_MAX_LODS) return false;
        if (revision(p)) return true;
        const auto query = csgCoarseQueryBounds(config_, p.x, p.y, p.z, p.lod);
        if (boundsOverlap(live_, query)) {
            if (!spatial_.isBuilt()) return true;
            const int span = static_cast<int>(coarseGroupSpan(p.lod));
            const auto group = coarseGroupOf(p.x * span, p.y * span, p.z * span, p.lod,
                                              config_.gridX, config_.gridY, config_.gridZ);
            if (group.valid && spatial_.mayHoldGeometry(p.lod, group.index)) return true;
            // The index aggregates exact cells. Coarse taps straddle their
            // faces, so a nominally empty cell can still sample a neighbour.
            // Check the compiler's padded box against at most MaxPrimitives
            // leaves rather than traversing a coarse cell's entire fine grid.
            if (p.lod > 0 && group.valid) {
                for (const auto& node : tree_.nodes())
                    if (node.isPrimitive && boundsOverlap(tree_.influenceBounds(node.uuid), query))
                        return true;
            }
        }
        for (auto& layer : layers_)
            if (layer->occupied(p)) return true;
        return false;
    }

    void Density::rebuildIndex() {
        // The shared CSR index uses one offset per fine cell. Bound rebuild work
        // on the editor thread. Larger grids keep the conservative hull oracle.
        constexpr size_t maxCells = 128u * 20 * 128;
        const auto cells = size_t(config_.gridX) * config_.gridY * config_.gridZ;
        if (!live_.isEmpty() && cells <= maxCells)
            spatial_.build(tree_, config_, {}, 0);
        else
            spatial_.clear();
    }

    std::string Density::unsupportedReason(const entt::registry& scene) {
        const auto settings = core::SceneSerializer::voxelSettingsOf(scene);
        if (auto reason = checkSources(scene, settings); !reason.empty()) return reason;
        CsgTree tree;
        tree.rebuild(scene, csgContextFromSettings(settings));
        return checkProgram(tree);
    }

    void Density::initialize(ID3D12Device* device, const entt::registry& scene) {
        settings_ = core::SceneSerializer::voxelSettingsOf(scene);
        if (auto reason = checkSources(scene, settings_); !reason.empty()) throw std::runtime_error(reason);
        config_ = {settings_.worldMin, settings_.worldMax, settings_.gridX, settings_.gridY, settings_.gridZ};
        tree_.rebuild(scene, csgContextFromSettings(settings_));
        if (auto reason = checkProgram(tree_); !reason.empty()) throw std::runtime_error(reason);
        bounds_ = live_ = tree_.worldBounds();
        tree_.clearDirty();
        layers_.clear();
        rebuildIndex();
        createPipeline(device, true);
    }

    WorldBounds Density::refresh(const entt::registry& scene) {
        const auto settings = core::SceneSerializer::voxelSettingsOf(scene);
        const auto reject = [this](const std::string& reason) {
            if (reason != lastError_) LOG_WARN("[DX12] Keeping the last valid CSG scene. {}", reason);
            lastError_ = reason;
            return WorldBounds{};
        };
        if (auto reason = checkSources(scene, settings); !reason.empty()) return reject(reason);

        const auto equal = [](DirectX::XMFLOAT3 a, DirectX::XMFLOAT3 b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        };
        const bool resized = settings.gridX != config_.gridX || settings.gridY != config_.gridY ||
                             settings.gridZ != config_.gridZ || !equal(settings.worldMin, config_.worldMin) ||
                             !equal(settings.worldMax, config_.worldMax);

        // Retain the last accepted snapshot until the new expression fits the
        // shader. The previous signatures also make deletions dirty on rebuild.
        auto candidate = tree_;
        candidate.rebuild(scene, csgContextFromSettings(settings));
        if (!resized && candidate.version() == tree_.version() && candidate.rejected().empty()) {
            lastError_.clear();
            return {};
        }
        if (auto reason = checkProgram(candidate); !reason.empty()) return reject(reason);
        lastError_.clear();
        settings_ = settings;
        config_ = {settings_.worldMin, settings_.worldMax, settings_.gridX, settings_.gridY, settings_.gridZ};
        const auto oldBounds = live_;
        // A stack intersection masks earlier layers even outside its own
        // footprint. Adding, muting or removing it can change that whole stack.
        const auto hasMask = [](const CsgTree& tree) {
            return std::any_of(tree.nodes().begin(), tree.nodes().end(), [](const CsgNode& node) {
                return node.isProceduralLayer && node.op == core::VoxelBlendMode::Intersect;
            });
        };
        const bool full = resized || hasMask(tree_) || hasMask(candidate);
        tree_ = std::move(candidate);
        bounds_ = live_ = tree_.worldBounds();
        const auto dirty = full ? boundsHull(oldBounds, live_) : tree_.dirtyWorldBox();
        tree_.clearDirty();
        rebuildIndex();
        return dirty;
    }

    void Density::initialize(ID3D12Device* device, const std::filesystem::path& scene) {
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
        spatial_.clear();
        createPipeline(device, false);
    }

    void Density::createPipeline(ID3D12Device* device, bool editable) {
        device_ = device;
        D3D12_ROOT_PARAMETER params[3]{};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[2].Constants.Num32BitValues = 9;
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
        const D3D_SHADER_MACRO flags[] = {
            {"LIVE_CSG", editable || !live_.isEmpty() ? "1" : "0"},
            {"FILTER_CSG", "1"}, {}};
        hr = D3DCompileFromFile(shader.c_str(), flags, D3D_COMPILE_STANDARD_FILE_INCLUDE,
                                "Generate", "cs_5_1", D3DCOMPILE_ENABLE_STRICTNESS, 0, &blob, &errors);
        check(hr, "Compile density shader", errors.Get());
        D3D12_COMPUTE_PIPELINE_STATE_DESC pso{};
        pso.pRootSignature = root_.Get();
        pso.CS = {blob->GetBufferPointer(), blob->GetBufferSize()};
        check(device->CreateComputePipelineState(&pso, IID_PPV_ARGS(&pipeline_)), "Density pipeline");
    }

    void Density::record(ID3D12GraphicsCommandList* list, const std::vector<Page>& batch,
                         unsigned frameIndex, ID3D12Resource* density, DensityDab dab) {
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
            if (dab.reuseFine && p.lod == 0) {
                job.layerCount = UINT32_MAX;
                std::memcpy(bytes.data() + n * sizeof(Job), &job, sizeof(job));
                continue;
            }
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
            if (auto it = staged_.find(p.slot); it != staged_.end()) {
                Blend overridePage{UINT32_MAX, 0, {}};
                for (unsigned h = 0; h < 8; ++h) {
                    const auto& data = it->second.bytes[h];
                    if (!data.empty()) overridePage.pages[h] = append(bytes, data.data(), data.size());
                }
                blends.push_back(overridePage);
            }
            if (!blends.empty()) {
                job.layers = append(bytes, blends.data(), blends.size() * sizeof(Blend));
                job.layerCount = static_cast<unsigned>(blends.size());
            }
            std::memcpy(bytes.data() + n * sizeof(Job), &job, sizeof(job));
        }

        staged_.clear();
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
        const float grid[] = {config_.worldMin.x, config_.worldMin.y, config_.worldMin.z, config_.getVoxelSizeX(),
                              dab.center.x, dab.center.y, dab.center.z, dab.radius, dab.strength};
        list->SetComputeRoot32BitConstants(2, 9, grid, 0);
        list->Dispatch((33*33*33 + 127) / 128, static_cast<unsigned>(batch.size()), 1);
    }
}
