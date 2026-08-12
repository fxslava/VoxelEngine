#pragma once
#include <cstdint>
#include <d3d12.h>
#include <cuda.h>

#include "scene/camera.h"
#include "core/shaderContracts.h" // ShaderVariableInfo used by MaterialComponent
#include "core/hash.h"           // hashString, used to key material properties

namespace rhi
{
	class gpuBuffer;
}

namespace core {

    enum class RenderPipeline {
        ClassicIA,
        BindlessTessellation,
        ParticlesAdditive
    };

    struct MeshComponent {
        uint32_t vbSrvIndex;
        uint32_t ibSrvIndex;

        D3D12_VERTEX_BUFFER_VIEW vbView{};
        D3D12_INDEX_BUFFER_VIEW ibView{};

        uint32_t indexCount;
        RenderPipeline pipeline = RenderPipeline::ClassicIA;

        DirectX::XMFLOAT3 aabbMin = {0.0f, 0.0f, 0.0f};
        DirectX::XMFLOAT3 aabbMax = {0.0f, 0.0f, 0.0f};

        uint32_t heightmapTexIdx = 0;
    };

    struct MaterialComponent {
        std::vector<uint8_t> constantBufferData;
        const std::unordered_map<uint32_t, ShaderVariableInfo>* propertyLayout = nullptr;

        void initialize(const std::unordered_map<uint32_t, ShaderVariableInfo>* layout, uint32_t bufferSize) {
            propertyLayout = layout;
            constantBufferData.resize(bufferSize, 0);
        }

        void setFloat3(uint32_t propertyHash, const float value[3]) {
            if (!propertyLayout) return;
            auto it = propertyLayout->find(propertyHash);
            if (it != propertyLayout->end() && it->second.size == sizeof(float) * 3) {
                memcpy(&constantBufferData[it->second.offset], value, sizeof(float) * 3);
            }
        }

        void setFloat4(uint32_t propertyHash, const float value[4]) {
            if (!propertyLayout) return;
            auto it = propertyLayout->find(propertyHash);
            if (it != propertyLayout->end() && it->second.size == sizeof(float) * 4) {
                memcpy(&constantBufferData[it->second.offset], value, sizeof(float) * 4);
            }
        }

        void setFloat(uint32_t propertyHash, float value) {
            if (!propertyLayout) return;
            auto it = propertyLayout->find(propertyHash);
            if (it != propertyLayout->end() && it->second.size == sizeof(float)) {
                memcpy(&constantBufferData[it->second.offset], &value, sizeof(float));
            }
        }

        void setUint(uint32_t propertyHash, uint32_t value) {
            if (!propertyLayout) return;
            auto it = propertyLayout->find(propertyHash);
            if (it != propertyLayout->end() && it->second.size == sizeof(uint32_t)) {
                memcpy(&constantBufferData[it->second.offset], &value, sizeof(uint32_t));
            }
        }

        // A bindless descriptor index is a uint like any other; the name is what
        // makes a call site readable. Kept as a distinct entry point rather than
        // asking every caller to say setUint, because "set this texture" and "set
        // this channel index" are different intentions on the same machinery --
        // see PBR_ROUGHNESS_CHANNEL in scene/scene.h for the other one.
        void setTexture(uint32_t propertyHash, uint32_t bindlessIndex) {
            setUint(propertyHash, bindlessIndex);
        }

        const void* getData() const { return constantBufferData.data(); }
        size_t getSize() const { return constantBufferData.size(); }
    };

    struct CameraComponent {
        camera cam;
        bool isMain;
        bool isActive = false;
    };

    struct PointLightComponent {
        DirectX::XMFLOAT3 color = { 1.0f, 1.0f, 1.0f };
        float intensity = 10.0f;
        float radius = 10.0f;
    };

    struct alignas(16) PointLightGPU {
        DirectX::XMFLOAT3 position;
        float radius;
        DirectX::XMFLOAT3 color;
        float intensity;
    };

    struct alignas(16) ParticleGPU {
        DirectX::XMFLOAT3 position;
        float life;
    };

    struct ParticleRenderComponent {
        rhi::gpuBuffer* renderBuffer = nullptr;
        uint32_t srvIndex = 0;                 
        uint32_t maxParticles = 0;             
        float particleSize = 0.1f;
        RenderPipeline pipeline = RenderPipeline::ParticlesAdditive;
    };

    struct CPUBoxEmitterComponent {
        DirectX::XMFLOAT3 boxMin;
        DirectX::XMFLOAT3 boxMax;
        bool needsUpdate = true;
    };

    struct CudaParticleRenderComponent {
        rhi::gpuBuffer* renderBuffer  = nullptr;
        uint32_t           srvIndex      = 0;
        CUexternalMemory   cudaExtMem    = nullptr;
        CUdeviceptr        cudaRenderBuf = 0;
        CUdeviceptr        cudaRenderCount = 0;
        uint32_t           maxParticles  = 0;
        float              particleSize  = 0.1f;
    };
}
