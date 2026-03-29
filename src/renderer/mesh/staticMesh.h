#pragma once
#include "rhi/resources/gpuResource.h"
#include "rhi/device/graphicsDevice.h"
#include "rhi/memory/stagingManager.h"
#include "rhi/device/d3d12CommandList.h"
#include <vector>

namespace renderer {
    using namespace rhi;

    struct vertex {
        float position[3];
        float color[4];
        float uv[2];
        float normal[3];
    };

    class staticMesh {
    protected:
        gpuBuffer vertexBuffer;
        gpuBuffer indexBuffer;
        
        D3D12_VERTEX_BUFFER_VIEW vertexBufferView{};
        D3D12_INDEX_BUFFER_VIEW indexBufferView{};
        
        uint32_t indexCount = 0;

    public:
        virtual ~staticMesh() = default;

        void create(graphicsDevice* device, stagingManager* stager, 
                    const std::vector<vertex>& vertices, const std::vector<uint16_t>& indices);
        
        void destroy();

        void draw(d3d12CommandList* cmdList) const;
    };

    class cubeMesh : public staticMesh {
    public:
        void generate(graphicsDevice* device, stagingManager* stager);
    };

}