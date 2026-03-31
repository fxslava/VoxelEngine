#pragma once
#include "core/iRenderer.h"
#include "core/components.h"

namespace core {
    class ResourceManager {
    private:
        iRenderer* renderer = nullptr;

    public:
        void initialize(iRenderer* r) { renderer = r; }
        
        uint32_t getFallbackTexture() { return renderer->createDefaultTexture(); }
        MeshComponent getFallbackMesh() { return renderer->createDefaultCube(); }
    };
}