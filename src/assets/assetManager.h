#pragma once
#include <string>
#include <vector>
#include <memory>
#include <mutex>
#include <future>
#include <unordered_map>
#include <atomic>

#include "core/iAssetSource.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/stagingManager.h"
#include "rhi/resources/gpuResource.h"
#include "rhi/resources/gpuTexture.h"

#ifndef VOXEL_DX12_ONLY
#include "compute/svo/voxelizer.h"
#endif

namespace geometry { struct Mesh; }

namespace core {
    enum class AssetState {
        Unloaded,
        LoadingCPU,
        UploadingGPU,
        Ready,
        Failed
    };

    struct AssetHandle {
        std::string uri;
        uint64_t id;
        std::atomic<AssetState> state{AssetState::Unloaded};

        DirectX::XMFLOAT3 aabbMin = { 3.402823466e+38F,  3.402823466e+38F,  3.402823466e+38F};
        DirectX::XMFLOAT3 aabbMax = {-3.402823466e+38F, -3.402823466e+38F, -3.402823466e+38F};

        std::atomic<uint32_t> textureIndex{0};
        std::atomic<uint32_t> vbIndex{0};
        std::atomic<uint32_t> ibIndex{0};
        uint32_t indexCount = 0;
#ifdef VOXEL_DX12_ONLY
        // Immutable after publishing Ready. Positions use the same local
        // coordinate frame as the mesh bounds and index buffer.
        std::vector<DirectX::XMFLOAT3> previewVertices;
        std::vector<uint32_t> previewIndices;
#endif

        D3D12_VERTEX_BUFFER_VIEW vbView{};
        D3D12_INDEX_BUFFER_VIEW ibView{};

        std::unique_ptr<rhi::gpuTexture> texture;
        std::unique_ptr<rhi::gpuBuffer> vertexBuffer;
        std::unique_ptr<rhi::gpuBuffer> indexBuffer;

        ~AssetHandle() {
            if (texture) texture->destroy();
            if (vertexBuffer) vertexBuffer->destroy();
            if (indexBuffer) indexBuffer->destroy();
        }
    };

#ifndef VOXEL_DX12_ONLY
    struct VoxelizationRequest {
        std::shared_ptr<AssetHandle>  handle;
        compute::svo::Voxelizer* voxelizer;
        compute::svo::VoxelizeOptions opts;
        CUtexObject                   heightmapTex;
    };
#endif

    struct GPUUploadTask {
        std::shared_ptr<AssetHandle> handle;
        bool isTexture = false;
        bool isShared = false;

        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t channels = 0;
        DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;

        uint32_t vertexStride = 0;
        uint32_t indexCount = 0;

        std::vector<uint8_t> rawData;
        std::vector<uint8_t> indexData;
    };

    struct AssetLoadProgress {
        uint32_t started  = 0;
        uint32_t inFlight = 0;

        bool idle() const { return inFlight == 0; }

        float fraction() const {
            if (started == 0) return 1.0f;
            if (inFlight >= started) return 0.0f;
            return static_cast<float>(started - inFlight) / static_cast<float>(started);
        }
    };

    class AssetManager : public IAssetSource {
    private:
        rhi::graphicsDevice* device;
        rhi::stagingManager* stager;

        std::unordered_map<uint64_t, std::shared_ptr<AssetHandle>> assetCache;
        std::mutex cacheMutex;

#ifndef VOXEL_DX12_ONLY
        std::unordered_map<uint64_t, VoxelizationRequest> m_voxelPending;
        std::mutex m_voxelPendingMutex;
#endif

        std::vector<GPUUploadTask> uploadQueue;
        std::mutex uploadMutex;

        uint32_t fallbackTextureIndex = 0;

        std::atomic<uint32_t> loadsStarted{ 0 };

        // Guarded by cacheMutex. Decoders publish only through uploadMutex.
        std::vector<std::future<void>> decoders;
        template<class Worker,class... Args>
        void decode(Worker worker,const std::shared_ptr<AssetHandle>& handle,Args... args);

        void workerLoadTexture(std::string uri, std::shared_ptr<AssetHandle> handle);
        void workerLoadGLTF(std::string uri, std::shared_ptr<AssetHandle> handle);
        void workerLoadHeightmap(std::string uri, std::shared_ptr<AssetHandle> handle, uint32_t width, uint32_t height);
        void workerCreateGrid(std::string uri, std::shared_ptr<AssetHandle> handle, uint32_t sizeX, uint32_t sizeZ, float width, float depth);

    public:
        static std::pair<float,float> normalizeHeightSamples(std::vector<float>& data);
        void initialize(rhi::graphicsDevice* dev, rhi::stagingManager* st, uint32_t fallbackTexIdx);
        void destroy();

        void setFallbackTextureIndex(uint32_t index) {
            fallbackTextureIndex = index;
        }

        uint32_t getFallbackTextureIndex() const {
            return fallbackTextureIndex;
        }

        // Merge local and mapped inputs by logical path. Never expose the
        // object store path as the persistent URI or a writable destination.
        static std::vector<std::string> catalogueFiles(const std::string& root);
        void update();
        void garbageCollect();

        AssetLoadProgress loadProgress() const;

        std::shared_ptr<AssetHandle> registerProceduralAsset(
            const std::string& uri,
            std::unique_ptr<rhi::gpuTexture> texture,
            uint32_t texBindlessIndex,
            std::unique_ptr<rhi::gpuBuffer> vb = nullptr,
            std::unique_ptr<rhi::gpuBuffer> ib = nullptr,
            uint32_t vbIndex = 0,
            uint32_t ibIndex = 0,
            uint32_t indexCount = 0
        );

        std::shared_ptr<AssetHandle> getAsset(const std::string& uri);

        std::shared_ptr<AssetHandle> loadTextureAsync(const std::string& uri);
        std::shared_ptr<AssetHandle> registerGeometry(const geometry::Mesh& mesh);
        std::shared_ptr<AssetHandle> loadMeshAsync(const std::string& uri);
        std::shared_ptr<AssetHandle> loadHeightmapAsync(const std::string& uri, uint32_t width, uint32_t height);
        std::shared_ptr<AssetHandle> loadGridAsync(const std::string& uri, uint32_t sizeX, uint32_t sizeZ, float width, float depth);

        std::vector<uint8_t> readRawBytesSync(const std::wstring& path) override;

#ifndef VOXEL_DX12_ONLY
        void requestVoxelization(
            std::shared_ptr<AssetHandle>  handle,
            compute::svo::Voxelizer* voxelizer,
            CUtexObject                   heightmapTex,
            compute::svo::VoxelizeOptions opts
        );
#endif
    };
}
