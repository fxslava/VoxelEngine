#pragma once
#include "scene/iScene.h"
#include "scene/components.h"
#include "scene/sceneComponents.h"   // TextureChannel, for the packed-map routing
#include "scene/transform.h"
#include "scene/camera.h"
#include "scene/cameraController.h"

#include "core/debugVariable.h"
#include "core/debugRegistry.h"
#include "core/logger.h"
#include <memory>
#include <iostream>

#include "compute/debug/dumpIntermediateBuffers.h"

// --- CUBE VARIABLES ---
static core::DebugVariable g_rotationSpeed("r_rotSpeed", 0.01f, "Speed of cube rotation");
static core::DebugVariable g_enableRotation("r_enableRotation", true, "Toggle cube animation");
static core::DebugVariable g_drawMode("r_drawMode", 
    core::EnumData{ 0, { "Classic IA Cube", "Compute Tessellated (Bindless)" } }, 
    "Select which cube to draw"
);

// --- HELMET VARIABLES ---
static core::DebugVariable g_helmetScale("r_helmetScale", 1.5f, "Scale of the helmet");
static core::DebugVariable g_helmetRotSpeed("r_helmetRotSpeed", 0.01f, "Speed of helmet rotation");
static core::DebugVariable g_enableHelmetRotation("r_enableHelmetRot", true, "Toggle helmet animation");

namespace core {
    // Hashes for the PBR parameters
    constexpr uint32_t PBR_ALBEDO_COLOR   = core::hashString("albedoColor");
    constexpr uint32_t PBR_ALBEDO_TEX     = core::hashString("albedoTexIdx");
    constexpr uint32_t PBR_NORMAL_TEX     = core::hashString("normalTexIdx");   
    constexpr uint32_t PBR_METALROUGH_TEX = core::hashString("metalRoughTexIdx");
    constexpr uint32_t PBR_ROUGHNESS      = core::hashString("roughness");
    constexpr uint32_t PBR_METALLIC       = core::hashString("metallic");
    constexpr uint32_t PBR_AO_TEX         = core::hashString("aoTexIdx");
    constexpr uint32_t PBR_EMISSIVE_TEX   = core::hashString("emissiveTexIdx");
    constexpr uint32_t PBR_EMISSIVE_COL   = core::hashString("emissiveColor");
    constexpr uint32_t PBR_OCCLUSION      = core::hashString("occlusion");
    constexpr uint32_t PBR_HEIGHT_TEX     = core::hashString("heightTexIdx");
    constexpr uint32_t PBR_HEIGHT_SCALE   = core::hashString("heightScale");

    // Which channel of the packed metallic-roughness map each scalar reads. The
    // names have to match cbuffer MaterialData in src/shaders/common.hlsli
    // exactly -- these hashes are looked up in a layout recovered by reflecting
    // that shader, so a typo here is a set() that silently does nothing.
    constexpr uint32_t PBR_ROUGHNESS_CHANNEL = core::hashString("roughnessChannel");
    constexpr uint32_t PBR_METALLIC_CHANNEL  = core::hashString("metallicChannel");

    class TestScene : public iScene {
    private:
        camera mainCamera;
        std::unique_ptr<core::iCameraController> activeCameraController;
        EngineContext* engine = nullptr;

        // --- Entities ---
        entt::entity myCubeEntity;
        entt::entity helmetEntity;
        entt::entity mountainEntity;

        // --- Async loading handles ---
        std::shared_ptr<AssetHandle> helmetMeshHandle;
        std::shared_ptr<AssetHandle> helmetTexHandle, helmetNormalHandle, helmetMRHandle, helmetAOHandle, helmetEmissiveHandle;
        
        std::shared_ptr<AssetHandle> mountainMeshHandle;
        std::shared_ptr<AssetHandle> mountainAlbedoHandle, mountainNormalHandle, mountainHeightmapHandle;

        rhi::gpuTexture* m_heightmapTex = nullptr;
        bool m_particlesSpawned = false;

        // --- Local CUDA resources (temporary, until moved inside SvoManager) ---
        CUexternalMemory m_cudaExtMem = nullptr;
        CUmipmappedArray m_cudaMipArray = nullptr;
        CUtexObject      m_cudaTexObject = 0;
        CUsurfObject     m_cudaSurface = 0;

        // ==========================================
        // PRIVATE INITIALIZATION HELPERS
        // ==========================================
        void setupCamera() {
            mainCamera.setPosition(0.0f, 1.5f, -3.0f);
            mainCamera.lookAt(0.0f, 0.0f, 0.0f);
            
            float aspect = (float)engine->device->getSettings().renderWidth / (float)engine->device->getSettings().renderHeight;
            mainCamera.setPerspective(3.141592654f / 4.0f, aspect, 0.1f, 10000.0f);

            activeCameraController = std::make_unique<core::FreeFlyCameraController>(
                engine, DirectX::XMFLOAT3{0.0f, 15.0f, -30.0f}
            );
            activeCameraController->possess(mainCamera);

            auto camEntity = registry.create();
            registry.emplace<CameraComponent>(camEntity, CameraComponent{mainCamera, true, true});
        }

        void spawnCube() {
            myCubeEntity = registry.create();
            registry.emplace<transform>(myCubeEntity, transform{ {-1.0f, 0.0f, 0.0f}, {0,0,0}, {1,1,1} });
            
            MaterialComponent cubeMat = engine->materials->createMaterial("StandardPBR");
            float whiteColor[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
            cubeMat.setFloat4(PBR_ALBEDO_COLOR, whiteColor);
            cubeMat.setTexture(PBR_ALBEDO_TEX, engine->assets->getAsset("sys://textures/fallback")->textureIndex.load());
            cubeMat.setFloat(PBR_ROUGHNESS, 0.9f); 
            cubeMat.setFloat(PBR_METALLIC, 0.0f);  
            registry.emplace<MaterialComponent>(myCubeEntity, std::move(cubeMat));
            
            auto cubeAsset = engine->assets->getAsset("sys://meshes/cube");
            MeshComponent cubeMesh{};
            cubeMesh.vbSrvIndex = cubeAsset->vbIndex.load();
            cubeMesh.ibSrvIndex = cubeAsset->ibIndex.load();
            cubeMesh.indexCount = cubeAsset->indexCount;
            cubeMesh.vbView = cubeAsset->vbView;
            cubeMesh.ibView = cubeAsset->ibView;
            cubeMesh.pipeline = RenderPipeline::ClassicIA;
            registry.emplace<MeshComponent>(myCubeEntity, cubeMesh);
        }

        void spawnHelmet() {
            helmetEntity = registry.create();
            float initialScale = g_helmetScale.asFloat();
            registry.emplace<transform>(helmetEntity, transform{ {1.0f, 0.0f, 0.0f}, {0.0f, 3.14f, 0.0f}, {initialScale, initialScale, initialScale} }); 

            MeshComponent emptyHelmetMesh{};
            emptyHelmetMesh.indexCount = 0; 
            emptyHelmetMesh.pipeline = RenderPipeline::ClassicIA;
            registry.emplace<MeshComponent>(helmetEntity, emptyHelmetMesh);

            MaterialComponent helmetMat = engine->materials->createMaterial("StandardPBR");
            float white[4] = {1,1,1,1};
            helmetMat.setFloat4(PBR_ALBEDO_COLOR, white);
            helmetMat.setTexture(PBR_ALBEDO_TEX, engine->assets->getAsset("sys://textures/fallback")->textureIndex.load());
            helmetMat.setTexture(PBR_NORMAL_TEX, 0); 
            helmetMat.setTexture(PBR_METALROUGH_TEX, 0); 
            helmetMat.setFloat(PBR_ROUGHNESS, 1.0f);
            helmetMat.setFloat(PBR_METALLIC, 1.0f);
            helmetMat.setFloat(PBR_OCCLUSION, 1.0f);

            // Default_metalRoughness.jpg is a glTF packed map: roughness in G,
            // metallic in B. Both scalars sample the one texture bound above --
            // PBR_METALROUGH_TEX -- and these two say which channel each takes.
            //
            // Set explicitly rather than left at the buffer's zeroes, which mean R
            // for both -- and R in this particular image is empty (its occlusion
            // ships separately as Default_AO.jpg, so the channel peaks at 3/255).
            // Routing both scalars there would hand the lighting pass roughness 0
            // and metallic 0 for every texel: a uniform polished dielectric, with
            // the scratches and the steel reading identically.
            helmetMat.setUint(PBR_ROUGHNESS_CHANNEL, static_cast<uint32_t>(TextureChannel::G));
            helmetMat.setUint(PBR_METALLIC_CHANNEL,  static_cast<uint32_t>(TextureChannel::B));
            helmetMat.setFloat3(PBR_EMISSIVE_COL, white);
            helmetMat.setTexture(PBR_AO_TEX, 0);
            helmetMat.setTexture(PBR_EMISSIVE_TEX, 0);
            registry.emplace<MaterialComponent>(helmetEntity, std::move(helmetMat));

            helmetMeshHandle     = engine->assets->loadMeshAsync("file://assets/DamagedHelmet.gltf");
            helmetTexHandle      = engine->assets->loadTextureAsync("file://assets/Default_albedo.jpg"); 
            helmetNormalHandle   = engine->assets->loadTextureAsync("file://assets/Default_normal.jpg"); 
            helmetMRHandle       = engine->assets->loadTextureAsync("file://assets/Default_metalRoughness.jpg"); 
            helmetAOHandle       = engine->assets->loadTextureAsync("file://assets/Default_AO.jpg");
            helmetEmissiveHandle = engine->assets->loadTextureAsync("file://assets/Default_emissive.jpg");
        }

        void spawnMountain() {
            mountainEntity = registry.create();
            registry.emplace<transform>(mountainEntity, transform{ {0.0f, -50.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f} }); 

            MaterialComponent mountainMat = engine->materials->createMaterial("StandardPBR");
            // Keep only the parameters needed for the heights (scale)
            mountainMat.setFloat(PBR_HEIGHT_SCALE, 300.0f); 
            registry.emplace<MaterialComponent>(mountainEntity, std::move(mountainMat));

            // Load ONLY the heightmap. The old mountain's mesh, albedo, and normal are no longer needed!
            mountainHeightmapHandle = engine->assets->loadHeightmapAsync("file://assets/mountain_raw.r32", 4097, 4097);
        }

        void setupLighting() {
            createPointLight({ -1.5f, 0.5f, 0.0f }, { 1.0f, 0.4f, 0.0f }, 15.0f, 5.0f);
            createPointLight({ 1.5f, 1.0f, -1.0f }, { 0.0f, 0.6f, 1.0f }, 25.0f, 7.0f);
            createPointLight({ 0.0f, -1.0f, 0.0f }, { 1.0f, 0.0f, 0.5f }, 20.0f, 6.0f);
            createPointLight({ 0.0f, 1.0f, 2.5f }, { 0.0f, 1.0f, 0.2f }, 30.0f, 10.0f);
        }

        entt::entity createPointLight(const DirectX::XMFLOAT3& pos, const DirectX::XMFLOAT3& color, float intensity, float radius) {
            auto entity = registry.create();
            registry.emplace<transform>(entity, transform{ pos, {0,0,0}, {1,1,1} });
            registry.emplace<PointLightComponent>(entity, PointLightComponent{ color, intensity, radius });
            return entity;
        }

        // ==========================================
        // ASYNC LOADING HANDLING (POP-INS)
        // ==========================================
        void processAsyncPopins() {
            // --- HELMET (geometry and textures) ---
            if (helmetMeshHandle && helmetMeshHandle->state == AssetState::Ready) {
                auto& hMesh = registry.get<MeshComponent>(helmetEntity);
                hMesh.vbSrvIndex = helmetMeshHandle->vbIndex.load();
                hMesh.ibSrvIndex = helmetMeshHandle->ibIndex.load();
                hMesh.vbView = helmetMeshHandle->vbView;
                hMesh.ibView = helmetMeshHandle->ibView;
                hMesh.indexCount = helmetMeshHandle->indexCount;
                helmetMeshHandle.reset();
            }

            auto& hMat = registry.get<MaterialComponent>(helmetEntity);
            if (helmetTexHandle && helmetTexHandle->state == AssetState::Ready) { hMat.setTexture(PBR_ALBEDO_TEX, helmetTexHandle->textureIndex.load()); helmetTexHandle.reset(); }
            if (helmetNormalHandle && helmetNormalHandle->state == AssetState::Ready) { hMat.setTexture(PBR_NORMAL_TEX, helmetNormalHandle->textureIndex.load()); helmetNormalHandle.reset(); }
            if (helmetMRHandle && helmetMRHandle->state == AssetState::Ready) { hMat.setTexture(PBR_METALROUGH_TEX, helmetMRHandle->textureIndex.load()); helmetMRHandle.reset(); }
            if (helmetAOHandle && helmetAOHandle->state == AssetState::Ready) { hMat.setTexture(PBR_AO_TEX, helmetAOHandle->textureIndex.load()); helmetAOHandle.reset(); }
            if (helmetEmissiveHandle && helmetEmissiveHandle->state == AssetState::Ready) { hMat.setTexture(PBR_EMISSIVE_TEX, helmetEmissiveHandle->textureIndex.load()); helmetEmissiveHandle.reset(); }

            // --- MOUNTAIN (heightmap, surface, and voxelization) ---
            // A load failure is NOT a silent no-op: without the heightmap there is no voxelization,
            // no SVO pages — the voxel world will not render at all.
            if (mountainHeightmapHandle && mountainHeightmapHandle->state == AssetState::Failed) {
                LOG_CRITICAL("[Scene] Heightmap '{}' FAILED to load — voxelization skipped, voxel terrain will NOT render!",
                             mountainHeightmapHandle->uri);
                std::cout << "[Scene][CRITICAL] Heightmap asset missing/unreadable ("
                          << mountainHeightmapHandle->uri << ") — voxels cannot render!\n";
                mountainHeightmapHandle.reset();
            }

            if (mountainHeightmapHandle && mountainHeightmapHandle->state == AssetState::Ready) {
                auto& mMat = registry.get<MaterialComponent>(mountainEntity);
                mMat.setTexture(PBR_HEIGHT_TEX, mountainHeightmapHandle->textureIndex.load());

                float TARGET_MOUNTAIN_HEIGHT_METERS = 300.0f;
                mMat.setFloat(PBR_HEIGHT_SCALE, TARGET_MOUNTAIN_HEIGHT_METERS);
                
                m_heightmapTex = mountainHeightmapHandle->texture.get();
                
                // 1. Elegant one-line import of everything
                bool success = engine->cuda->importDx12TextureAndSurface(
                    m_heightmapTex->getSharedHandle(),
                    m_heightmapTex->getAllocationSize(),
                    m_heightmapTex->getWidth(),
                    m_heightmapTex->getHeight(),
                    m_heightmapTex->getMipLevels(),
                    m_heightmapTex->getFormat(),
                    &m_cudaExtMem,
                    &m_cudaMipArray,
                    &m_cudaTexObject,
                    &m_cudaSurface
                );

                if (success) {
                    // 2. NOT published as the global fallback any more.
                    //
                    // This used to call setGlobalFallback() with the imported
                    // heightmap, making this one texture the world's 2.5D
                    // surface. That is the arrangement the hybrid terrain
                    // rework replaced: the fallback is now the composited
                    // TerrainCanvas the SvoManager owns, whose texels are
                    // ABSOLUTE world metres rather than a normalised sample.
                    // Publishing a 0..1 heightfield through the same handles
                    // would leave voxel_tile.hlsl -- which no longer applies
                    // heightScale -- drawing the terrain flat at the world
                    // floor.
                    //
                    // The voxelisation below is untouched: it reads the CUDA
                    // texture directly and does not go through the SvoManager.

                    // 3. Launch the voxelizer
                    auto worldConfig = engine->svoManager->getWorldConfig();
                    compute::svo::VoxelizeOptions opts{};
                    opts.worldMinX = worldConfig.worldMin.x; opts.worldMinY = worldConfig.worldMin.y; opts.worldMinZ = worldConfig.worldMin.z;
                    opts.worldMaxX = worldConfig.worldMax.x; opts.worldMaxZ = worldConfig.worldMax.z;
                    opts.worldMaxY = worldConfig.worldMin.y + TARGET_MOUNTAIN_HEIGHT_METERS;
                    opts.heightmapWidth  = m_heightmapTex->getWidth(); 
                    opts.heightmapHeight = m_heightmapTex->getHeight();

                    std::cout << "[Scene] Starting heightmap voxelization using voxel world bounds...\n";
                    engine->voxelizer->voxelizeHeightmap(m_cudaTexObject, opts, [this]() {
                        std::cout << "[Scene] Voxelization complete!\n";
                        CUDA_CHECK(cuStreamSynchronize(engine->cuda->getAsyncStream()));
                    });
                } else {
                    LOG_CRITICAL("[Scene] CUDA import of heightmap texture FAILED — voxelization skipped, voxel terrain will NOT render!");
                    std::cout << "[Scene][CRITICAL] CUDA/DX12 heightmap interop import failed — voxels cannot render!\n";
                }

                mountainHeightmapHandle.reset();
            }

            // --- PARTICLE SPAWN (once the terrain is ready) ---
            if (!m_particlesSpawned) {
                // Fetch both the texture (for reading heights) and the surface (for writing)
                CUtexObject globalFallbackTex = engine->svoManager->getGlobalHeightmapCuda();
                CUsurfObject globalFallbackSurf = engine->svoManager->getGlobalHeightmapSurface();
                
                if (globalFallbackTex != 0 && globalFallbackSurf != 0) {
                    // 1. Take the global world dimensions from SvoManager
                    auto worldConfig = engine->svoManager->getWorldConfig();
                    float terrainScale = engine->svoManager->getGlobalHeightScale();
                    
                    // 2. Terrain bounds (across the whole voxel world)
                    DirectX::XMFLOAT3 terrainAabbMin = worldConfig.worldMin;
                    DirectX::XMFLOAT3 terrainAabbMax = worldConfig.worldMax;
                    terrainAabbMax.y = terrainAabbMin.y + terrainScale; 

                    // --- TEMPORARILY DISABLED: the old visual rain ---
                    /*
                    DirectX::XMFLOAT3 spawnMin = { terrainAabbMin.x, terrainAabbMax.y + 10.0f,  terrainAabbMin.z };
                    DirectX::XMFLOAT3 spawnMax = { terrainAabbMax.x, terrainAabbMax.y + 150.0f, terrainAabbMax.z };

                    engine->particles->spawnCudaEmitter(
                        registry, 
                        1000000, 
                        spawnMin, spawnMax, 0.05f,
                        globalFallbackTex, 
                        terrainAabbMin, terrainAabbMax, terrainScale
                    );
                    */

                    // --- ENABLED: the new hydraulic erosion system ---
                    // A pool of 500k-1M particles usually gives an excellent realtime result for erosion
                    engine->particles->spawnErosionSystem(
                        registry, 
                        10000000,             
                        globalFallbackTex,  
                        globalFallbackSurf, 
                        m_heightmapTex->getWidth(),  // <-- Width
                        m_heightmapTex->getHeight(), // <-- Height
                        terrainAabbMin,     
                        terrainAabbMax,     
                        0.05f               
                    );
                    
                    m_particlesSpawned = true;
                    std::cout << "[Scene] Lagrangian Erosion system spawned over voxel world bounds.\n";
                }
            }
        }

        // ==========================================
        // ANIMATION LOGIC
        // ==========================================
        void updateAnimations(float /*deltaTime*/) {
            // Cube animation
            if (g_enableRotation.asBool()) {
                auto& tf = registry.get<transform>(myCubeEntity);
                tf.rotation.y += g_rotationSpeed.asFloat();
                tf.rotation.x += g_rotationSpeed.asFloat() * 0.5f; 
            }

            auto& cubeMesh = registry.get<MeshComponent>(myCubeEntity);
            cubeMesh.pipeline = (g_drawMode.asEnum() == 0) ? RenderPipeline::ClassicIA : RenderPipeline::BindlessTessellation;

            // Helmet animation
            auto& helmetTf = registry.get<transform>(helmetEntity);
            float s = g_helmetScale.asFloat();
            helmetTf.scale = { s, s, s };
            
            if (g_enableHelmetRotation.asBool()) {
                helmetTf.rotation.y += g_helmetRotSpeed.asFloat();
            }
        }

    public:
        const camera& getMainCamera() const override { return mainCamera; }

        void init(EngineContext* ctx) override {
            engine = ctx;
            setupCamera();
            spawnCube();
            spawnHelmet();
            spawnMountain();
            setupLighting();
        }

        void unload() override {
            iScene::unload();
            
            // Temporary: clean up the local CUDA resources.
            // Once importDx12Texture moves inside SvoManager, these lines can be removed.
            if (m_cudaSurface) cuSurfObjectDestroy(m_cudaSurface);
            if (m_cudaTexObject) cuTexObjectDestroy(m_cudaTexObject);
            if (m_cudaMipArray) cuMipmappedArrayDestroy(m_cudaMipArray);
            if (m_cudaExtMem) cuDestroyExternalMemory(m_cudaExtMem);
        }

        void update(float deltaTime) override {
            // 1. Update the camera
            float aspect = (float)engine->device->getSettings().renderWidth / (float)engine->device->getSettings().renderHeight;
            mainCamera.setAspectRatio(aspect);

            if (activeCameraController) {
                activeCameraController->update(deltaTime, mainCamera);
                auto view = registry.view<CameraComponent>();
                for (auto entity : view) {
                    auto& camComp = registry.get<CameraComponent>(entity);
                    if (camComp.isActive) camComp.cam = mainCamera;
                }
            }

            // 2. Process async object loading
            processAsyncPopins();

            // 3. Update the animations
            updateAnimations(deltaTime);

            // 4. Update the transform history for interpolation/TAA
            auto view = registry.view<transform>();
            for (auto entity : view) {
                registry.get<transform>(entity).updateHistory();
            }
        }
    };
}