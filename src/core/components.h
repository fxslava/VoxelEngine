#pragma once
#include <cstdint>
#include "core/camera.h"

namespace core {
    
    struct MeshComponent {
        uint32_t vbSrvIndex;
        uint32_t ibSrvIndex;
        uint32_t indexCount;
        void* meshPtr;
    };

    struct MaterialComponent {
        uint32_t textureIndex;
    };

    struct CameraComponent {
        camera cam;
        bool isMain;
    };
}