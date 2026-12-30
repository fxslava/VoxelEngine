#pragma once

#include "compute/svo/csgSpatialIndex.h"
#include "dxcompute/rawLayer.h"
#include "compute/svo/voxelDataProvider.h"
#include "compute/svo/terrainStore.h"
#include <functional>
#include <d3d12.h>
#include <wrl/client.h>

namespace dxcompute {
    // Set once before editor startup, before any render or sampler threads.
    inline bool traceDensityDispatches = false;

    // The registry owns the immutable input files. GPU consumers retain a
    // reference to their current generation, including across asynchronous saves.
    struct LayerAsset {
        std::filesystem::path path;
        std::shared_ptr<RawLayer> source;
        bool temporary = false;
        ~LayerAsset();
    };
    using LayerSet = std::vector<std::shared_ptr<LayerAsset>>;

    // X, Z and Y negative faces already visited in this dab. Keeping the
    // input faces prevents an in-place sweep from smearing across page edges.
    struct SmoothInput {
        unsigned output = 0;
        unsigned neighbors[6]{};
        const uint8_t* previous[3]{};
    };
    struct DensityDab {
        DirectX::XMFLOAT3 center{};
        float radius = 0, strength = 0;
        bool reuseFine = false;
        bool flatten = false;
        bool smooth = false;
    };

    class Density {
    public:
        void initialize(ID3D12Device* device, const std::filesystem::path& scene);
        // A contact capture does not use the renderer's spatial index. Copy
        // resolved CSG and immutable sources on the scene thread. Program
        // validation and GPU setup run on the consumer before its first read.
        void captureContact(const entt::registry& scene, const compute::svo::CsgTree* model);
        void prepareContact(ID3D12Device* device);
        void initializeBake(ID3D12Device* device, const compute::svo::SvoWorldConfig& world,
                            compute::svo::CsgTree tree, uint64_t layer);
        static bool loadLayers(entt::registry&, const std::filesystem::path& directory);
        using LayerWriter = std::function<bool(const std::filesystem::path&)>;
        static LayerWriter saveLayers(const entt::registry&);
        static LayerSet sources(const entt::registry&,bool visibleOnly=false);

        // Live editing consumes the editor's registry. Nothing here owns entities,
        // schedules pages or invalidates residency directly.
        static constexpr unsigned MaxPrimitives = 32, MaxNodes = 128;
        static std::string unsupportedReason(const entt::registry& scene);
        void initialize(ID3D12Device* device, const entt::registry& scene);
        // The hull is a broad phase only. Render residency can also request
        // the contributing boxes to preserve slots between disjoint edits.
        compute::svo::WorldBounds refresh(const entt::registry& scene,
                                         std::vector<compute::svo::WorldBounds>* regions=nullptr);

        void setProvider(compute::svo::VoxelDataProvider* p) { edits_ = p; resetStreaming(); }
        void setBakeTree(const compute::svo::CsgTree& tree) { tree_ = tree; }
        void setIncludeProcedural(bool enabled) { includeProcedural_ = enabled; }
        uint64_t revision(const Page& page) const;
        // Stage immutable copies only for jobs funded by the caller.
        bool stage(const Page& page, uint64_t& revision, bool includeHalo = true,
                   bool wait = false, bool includeTerrain = true);
        // A private bake verifier supplies the exact pre-CSG page the
        // edited stack would produce without publishing the transaction.
        void stageBakeBase(const Page& page, const uint8_t* samples);
        void clearStaging() { staged_.clear(); terrainBytes_ = 0; }
        static constexpr size_t TerrainStageLimit = 16u << 20;
        size_t terrainStagedBytes() const { return terrainBytes_; }
        uint64_t uploadBytes() const;

        // The caller fences reuse of the upload slot, then orders this UAV
        // before the mesher reads it on the compute queue.
        void record(ID3D12GraphicsCommandList* list, const std::vector<Page>& batch,
                    unsigned frameIndex, ID3D12Resource* density, DensityDab dab = {},
                    const SmoothInput* smooth = nullptr);

        const compute::svo::SvoWorldConfig& config() const { return config_; }
        const core::GlobalVoxelSettings& settings() const { return settings_; }
        compute::svo::WorldBounds bounds() const { return bounds_; }
        bool occupied(const Page& page, bool includeSolid = false) const;

    private:
        // Executable code is immutable. No queue, uploads or buffers are shared.
        struct Program {
            Microsoft::WRL::ComPtr<ID3D12RootSignature> root;
            Microsoft::WRL::ComPtr<ID3D12PipelineState> pipeline, frozen;
        };
        std::shared_ptr<Program> program_;
        void createPipeline(ID3D12Device* device);
        void rebuildIndex();

        struct Snapshot {
            compute::svo::VoxelChunkKey key;
            std::array<std::vector<uint8_t>, 8> bytes;
            std::vector<std::array<RawLayer::Snapshot, 8>> sectors;
            std::array<compute::svo::TerrainStack, 8> terrain;
            size_t terrainBytes = 0;
        };
        std::unordered_map<unsigned, Snapshot> staged_;
        size_t terrainBytes_ = 0;
        void resetStreaming() {
            clearStaging();
            trimOnReuse_.fill(true);
        }
        compute::svo::VoxelDataProvider* edits_ = nullptr;
        entt::registry registry_;
        compute::svo::CsgTree tree_;
        compute::svo::CsgSpatialIndex spatial_;
        std::string lastError_;
        core::GlobalVoxelSettings settings_{};
        compute::svo::SvoWorldConfig config_{};
        compute::svo::WorldBounds live_, bounds_;
        LayerSet layers_;
        uint64_t bakeLayer_ = 0;
        bool includeProcedural_ = true;
        void updateBounds();
        Microsoft::WRL::ComPtr<ID3D12Device> device_;
        std::array<Microsoft::WRL::ComPtr<ID3D12Resource>, 3> uploads_;
        // Never share writable descriptors with another queue or ring.
        std::array<Microsoft::WRL::ComPtr<ID3D12DescriptorHeap>, 3> views_;
        std::array<bool, 3> trimOnReuse_{};
    };
}
