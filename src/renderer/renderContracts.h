#pragma once
#include <DirectXMath.h>
#include <cstdint>

namespace renderer {

    // ==========================================
    // Register: b0 (Root Constants / Push Constants)
    // Size: strictly 16 bytes (4 x uint32_t)
    // ==========================================
    struct alignas(16) PushConstants {
        uint32_t vbIdx;       // Vertex buffer index (or inVertIdx for compute)
        uint32_t chunkId;     // Submesh/chunk index (or inIdxIdx for compute)
        uint32_t materialId;  // Material ID (or outUavIdx for compute)
        uint32_t extraData;   // Free slot for padding or custom logic
    };

    // ==========================================
    // Register: b1 (Constant Buffer View)
    // Size: multiple of 256 bytes (DX12 requirement for CBVs)
    // ==========================================
    struct alignas(256) SceneData {
        DirectX::XMMATRIX model;
        DirectX::XMMATRIX view;
        DirectX::XMMATRIX proj;
        DirectX::XMMATRIX mvp;
        DirectX::XMMATRIX prevMvp; // The object's matrix in the previous frame
        DirectX::XMFLOAT2 jitter;  // Camera offset (in UV coordinates: -1..1)
        DirectX::XMFLOAT2 _pad;    // Alignment to 16 bytes
    };

    // ==========================================
    // Register: b1 (uses the same CBV slot as SceneData)
    // ==========================================
    struct alignas(256) LightingData {
        DirectX::XMFLOAT4 cameraPos;
        DirectX::XMFLOAT4 lightDir;   // xyz = direction, w = intensity
        DirectX::XMFLOAT4 lightColor; // rgb = color
        uint32_t albedoTexIdx;
        uint32_t normalTexIdx;
        uint32_t emissiveAoTexIdx;
        uint32_t worldPosTexIdx;
        uint32_t velocityTexIdx; 
        uint32_t viewMode; // Our g_viewMode
        // --- [NEW] FOR POINT LIGHTS ---
        uint32_t pointLightsBufferIdx; // StructuredBuffer index in the bindless heap
        uint32_t pointLightCount;      // How many lights in the frame
    };

	// ==========================================
    // Register: b2 (Material Data)
    // ==========================================
    struct alignas(256) MaterialData {
        DirectX::XMFLOAT4 albedoColor;
        DirectX::XMFLOAT3 emissiveColor;
        float roughness;
        float metallic;
        float occlusion;
        uint32_t albedoTexIdx;
        uint32_t normalTexIdx;
        uint32_t metalRoughTexIdx;
        uint32_t aoTexIdx;
        uint32_t emissiveTexIdx;
        uint32_t heightTexIdx;
        float heightScale;
    };

    // ==========================================
    // [NEW] Register: b4 (Voxel World Config)
    // ==========================================
    struct alignas(256) VoxelWorldData {
        uint32_t gridDimensionsX;
        uint32_t gridDimensionsY;
        uint32_t gridDimensionsZ;
        uint32_t voxelPageSize;
        
        DirectX::XMFLOAT3 worldMin;
        float voxelSize;
    };

    // --- !!! These are the new CUDA contracts that globalRootSignature must account for

    // 16 bytes: for classic DrawInstanced (voxels)
    struct alignas(16) DrawIndirectArgs {
        uint32_t VertexCountPerInstance; 
        uint32_t InstanceCount;          
        uint32_t StartVertexLocation;    
        uint32_t StartInstanceLocation;  
    };

    // 20 bytes: for DrawIndexedInstanced (landscape patch tiles)
    struct alignas(4) DrawIndexedIndirectArgs {
        uint32_t IndexCountPerInstance;
        uint32_t InstanceCount;
        uint32_t StartIndexLocation;
        int32_t  BaseVertexLocation;
        uint32_t StartInstanceLocation;
    };

    // 4 bytes per heightmap patch instance
    struct alignas(4) TileInstance {
        uint32_t packedXZ; // [16-bit X] [16-bit Z]
    };

    // 4 bytes per shell voxel instance
    struct alignas(4) ShellInstance {
        uint16_t x;
        uint16_t y;
        uint16_t z;
        uint16_t color565; // RGB565 voxel color (white for now: 0xFFFF)
    };
}