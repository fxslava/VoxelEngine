#pragma once
#include <cstdint>
#include <d3d12.h>
#include "core/camera.h"

namespace core {
    
    enum class RenderPipeline {
        ClassicIA,
        BindlessTessellation
    };

    struct MeshComponent {
        uint32_t vbSrvIndex;
        uint32_t ibSrvIndex;

        D3D12_VERTEX_BUFFER_VIEW vbView{};
        D3D12_INDEX_BUFFER_VIEW ibView{};

        uint32_t indexCount;
        RenderPipeline pipeline = RenderPipeline::ClassicIA;
    };

    struct MaterialComponent {
        uint32_t textureIndex;
    };

    struct CameraComponent {
        camera cam;
        bool isMain;
    };
}