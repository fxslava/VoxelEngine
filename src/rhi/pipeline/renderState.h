#pragma once
#include <d3d12.h>

namespace rhi {
    
    // Чистый контейнер стейтов
    struct RenderStateDesc {
        D3D12_RASTERIZER_DESC rasterizer;
        D3D12_BLEND_DESC blend;
        D3D12_DEPTH_STENCIL_DESC depthStencil;

        // --- Фабрики пресетов ---

        // 1. Стандартный (Непрозрачный, читает и пишет Depth, Back-face Culling)
        static RenderStateDesc Opaque();

        // 2. Для наших частиц! (Аддитивный бленд, читает Depth, но НЕ пишет)
        static RenderStateDesc Additive();

        // 3. Для UI / ImGui (Альфа-бленд, без Depth)
        static RenderStateDesc AlphaBlendNoDepth();

        // 4. Задел на будущее (Твои стенсил-тени)
        static RenderStateDesc StencilWrite();

        static RenderStateDesc NoDepth();
    };
}