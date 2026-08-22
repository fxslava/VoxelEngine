#pragma once

#include "compute/cudaManager.h"
#include "compute/svo/canvasContracts.h"
#include "compute/svo/terrainFootprint.h"
#include "scene/sceneComponents.h"

#include <cstdint>
#include <vector>

namespace rhi { class gpuTexture; }
namespace renderer { class renderTargetManager; }

namespace compute::svo {
    inline constexpr uint32_t kDefaultCanvasResolution = 8192;

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4324)
#endif

    struct TerrainLayer {
        uint64_t stableId = 0;

        int32_t layerOrder = 0;

        CUtexObject tex = 0;

        CanvasLayerParams params{};

        BakeRect rect;
    };

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

    class PersistentSculptLayer {
    public:
        bool ensureAllocated(CudaManager* cuda, uint32_t resolution);

        void destroy();

        bool isAllocated() const { return m_delta != 0; }

        CUdeviceptr deltaBuffer() const { return m_delta; }
        uint32_t    resolution()  const { return m_resolution; }

        const BakeRect& touchedExtent() const { return m_touched; }

        void markTouched(const BakeRect& rect) { m_touched.unionWith(rect); }

        void clear(CUstream stream);

    private:
        CUdeviceptr m_delta      = 0;
        uint32_t    m_resolution = 0;
        BakeRect    m_touched;
    };

    class TerrainCanvas {
    public:
        bool initialize(CudaManager* cuda,
                        renderer::renderTargetManager* rtManager,
                        const SvoWorldConfig& config,
                        uint32_t resolution);

        void destroy();

        bool isReady() const { return m_heightSurface != 0 && m_coverSurface != 0; }

        CUsurfObject heightSurface() const { return m_heightSurface; }
        CUtexObject  heightTexture() const { return m_heightTexture; }
        CUsurfObject coverSurface()  const { return m_coverSurface; }
        uint32_t     heightSrv()     const { return m_heightSrv; }
        uint32_t     coverSrv()      const { return m_coverSrv; }
        uint32_t     resolution()    const { return m_resolution; }

        void setLayers(std::vector<TerrainLayer> layers);

        const std::vector<TerrainLayer>& layers() const { return m_layers; }

        bool recomposite(const BakeRect& rect, CUstream stream);

        bool recompositeAll(CUstream stream);

        bool sculpt(float worldX, float worldZ, float radius, float strength, CUstream stream);

        bool raycast(float originX, float originY, float originZ,
                     float dirX, float dirY, float dirZ,
                     DirectX::XMFLOAT3* outHit);

        bool captureSculpt(core::SculptLayerData& out) const;

        bool restoreSculpt(const core::SculptLayerData& data, CUstream stream);

        PersistentSculptLayer&       sculptLayer()       { return m_sculpt; }
        const PersistentSculptLayer& sculptLayer() const { return m_sculpt; }

        float worldFloorY() const { return m_config.worldMin.y; }

    private:
        struct RectDispatch {
            uint32_t x0 = 0, z0 = 0, w = 0, h = 0;
            uint32_t gridX = 0, gridY = 0;
            float worldMinX = 0.0f, worldMinZ = 0.0f;
            float stepX = 0.0f, stepZ = 0.0f;
            bool valid = false;
        };

        RectDispatch makeDispatch(const BakeRect& rect) const;

        CudaManager*   m_cuda = nullptr;
        SvoWorldConfig m_config{};
        uint32_t       m_resolution = 0;

        rhi::gpuTexture* m_heightTex = nullptr;
        rhi::gpuTexture* m_coverTex  = nullptr;

        CUexternalMemory m_heightExtMem = nullptr;
        CUmipmappedArray m_heightMipArray = nullptr;
        CUsurfObject     m_heightSurface = 0;
        CUtexObject      m_heightTexture = 0;
        uint32_t         m_heightSrv = 0;

        CUexternalMemory m_coverExtMem = nullptr;
        CUmipmappedArray m_coverMipArray = nullptr;
        CUsurfObject     m_coverSurface = 0;
        CUtexObject      m_coverTextureObj = 0;
        uint32_t         m_coverSrv = 0;

        std::vector<TerrainLayer> m_layers;
        PersistentSculptLayer     m_sculpt;

        CUdeviceptr m_rayResult = 0;
    };

}
