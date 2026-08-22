#pragma once
#include "rhi/device/d3d12CommandList.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/dynamicBufferManager.h"
#include "rhi/memory/poolDescriptorAllocator.h"
#include "rhi/resources/gpuTexture.h"

#include <imgui.h>

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace core {
    class AssetManager;
    class MaterialLibrary;
}

namespace editor {
    enum class ThumbnailKind : uint8_t {
        Texture,
        Mesh,
        Material
    };

    class ThumbnailCache {
    public:
        static constexpr uint32_t kResolution     = 256;
        static constexpr uint32_t kMaxTargets     = 48;
        static constexpr uint32_t kRendersPerFrame = 2;

        void initialize(rhi::graphicsDevice* device,
                        rhi::poolDescriptorAllocator* rtvAllocator,
                        rhi::poolDescriptorAllocator* dsvAllocator,
                        rhi::dynamicBufferManager* dynamicBufferManager,
                        core::AssetManager* assetManager,
                        core::MaterialLibrary* materialLibrary,
                        ID3D12PipelineState* meshPipeline,
                        ID3D12RootSignature* rootSignature);

        void destroy();

        ImTextureID request(const std::string& uri, ThumbnailKind kind, bool hovered);

        void render(rhi::d3d12CommandList& cmdList, uint32_t frameIndex);

        void invalidate();

    private:
        struct Entry {
            rhi::gpuTexture target;
            bool ready = false;
            bool queued = false;
        };

        Entry* acquire(const std::string& uri);

        bool draw(rhi::d3d12CommandList& cmdList,
                  uint32_t frameIndex,
                  const std::string& uri,
                  ThumbnailKind kind,
                  Entry& entry);

        rhi::graphicsDevice* device = nullptr;
        rhi::poolDescriptorAllocator* rtvHeap = nullptr;
        rhi::poolDescriptorAllocator* dsvHeap = nullptr;
        rhi::dynamicBufferManager* dynamicBuffers = nullptr;
        core::AssetManager* assets = nullptr;
        core::MaterialLibrary* materials = nullptr;
        ID3D12PipelineState* meshPso = nullptr;
        ID3D12RootSignature* globalRootSignature = nullptr;

        rhi::gpuTexture sharedDepth;

        std::unordered_map<std::string, std::unique_ptr<Entry>> entries;

        std::vector<std::pair<std::string, ThumbnailKind>> pending;

        bool budgetWarningLogged = false;
    };
}
