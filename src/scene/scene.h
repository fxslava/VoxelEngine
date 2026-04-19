#pragma once
#include "scene/iScene.h"
#include "scene/components.h"
#include "scene/transform.h"
#include "scene/camera.h"
#include "scene/cameraController.h"

#include "core/debugVariable.h"
#include "core/debugRegistry.h"
#include <memory>
#include <iostream>

#include "compute/debug/dumpIntermediateBuffers.h"

// --- ПЕРЕМЕННЫЕ ДЛЯ КУБА ---
static core::DebugVariable g_rotationSpeed("r_rotSpeed", 0.01f, "Speed of cube rotation");
static core::DebugVariable g_enableRotation("r_enableRotation", true, "Toggle cube animation");
static core::DebugVariable g_drawMode("r_drawMode", 
    core::EnumData{ 0, { "Classic IA Cube", "Compute Tessellated (Bindless)" } }, 
    "Select which cube to draw"
);

// --- ПЕРЕМЕННЫЕ ДЛЯ ШЛЕМА ---
static core::DebugVariable g_helmetScale("r_helmetScale", 1.5f, "Scale of the helmet");
static core::DebugVariable g_helmetRotSpeed("r_helmetRotSpeed", 0.01f, "Speed of helmet rotation");
static core::DebugVariable g_enableHelmetRotation("r_enableHelmetRot", true, "Toggle helmet animation");

namespace core {
    // Хэши для PBR параметров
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

    class TestScene : public iScene {
    private:
        camera mainCamera;
        std::unique_ptr<core::iCameraController> activeCameraController;
        EngineContext* engine = nullptr;

        // --- Сущности (Entities) ---
        entt::entity myCubeEntity;
        entt::entity helmetEntity;
        entt::entity mountainEntity;

        // --- Хэндлы асинхронной загрузки ---
        std::shared_ptr<AssetHandle> helmetMeshHandle;
        std::shared_ptr<AssetHandle> helmetTexHandle, helmetNormalHandle, helmetMRHandle, helmetAOHandle, helmetEmissiveHandle;
        
        std::shared_ptr<AssetHandle> mountainMeshHandle;
        std::shared_ptr<AssetHandle> mountainAlbedoHandle, mountainNormalHandle, mountainHeightmapHandle;

        rhi::gpuTexture* m_heightmapTex = nullptr;
        bool m_particlesSpawned = false;

        // --- Локальные CUDA ресурсы (временно, пока не перенесем внутрь SvoManager) ---
        CUexternalMemory m_cudaExtMem = nullptr;
        CUmipmappedArray m_cudaMipArray = nullptr;
        CUtexObject      m_cudaTexObject = 0;

        // ==========================================
        // ПРИВАТНЫЕ ХЕЛПЕРЫ ИНИЦИАЛИЗАЦИИ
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

            MeshComponent mountainMesh{};
            mountainMesh.indexCount = 0; 
            mountainMesh.pipeline = RenderPipeline::ClassicIA;
            registry.emplace<MeshComponent>(mountainEntity, mountainMesh);

            MaterialComponent mountainMat = engine->materials->createMaterial("StandardPBR");
            float stoneColor[4] = { 0.4f, 0.4f, 0.4f, 1.0f };
            mountainMat.setFloat4(PBR_ALBEDO_COLOR, stoneColor);
            mountainMat.setFloat(PBR_ROUGHNESS, 0.95f);
            mountainMat.setFloat(PBR_METALLIC, 0.0f);
            mountainMat.setFloat(PBR_HEIGHT_SCALE, 300.0f); 
            registry.emplace<MaterialComponent>(mountainEntity, std::move(mountainMat));

            mountainMeshHandle      = engine->assets->loadGridAsync("sys://meshes/grid_1024", 1024, 1024, 2000.0f, 2000.0f);
            mountainHeightmapHandle = engine->assets->loadHeightmapAsync("file://assets/Mountain.r32", 8193, 8193);
            mountainAlbedoHandle    = engine->assets->loadTextureAsync("file://assets/Mountain_Albedo.png");
            mountainNormalHandle    = engine->assets->loadTextureAsync("file://assets/Mountain_Norm.png");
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
        // ОБРАБОТКА АСИНХРОННОЙ ЗАГРУЗКИ (POP-INS)
        // ==========================================
        void processAsyncPopins() {
            // --- ШЛЕМ (Геометрия и Текстуры) ---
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

            // --- ГОРА (Геометрия) ---
            if (mountainMeshHandle && mountainMeshHandle->state == AssetState::Ready) {
                auto& mMesh = registry.get<MeshComponent>(mountainEntity);
                mMesh.vbSrvIndex = mountainMeshHandle->vbIndex.load();
                mMesh.ibSrvIndex = mountainMeshHandle->ibIndex.load();
                mMesh.vbView = mountainMeshHandle->vbView;
                mMesh.ibView = mountainMeshHandle->ibView;
                mMesh.indexCount = mountainMeshHandle->indexCount;
                mMesh.aabbMin.x = mountainMeshHandle->aabbMin.x; mMesh.aabbMin.z = mountainMeshHandle->aabbMin.z;
                mMesh.aabbMax.x = mountainMeshHandle->aabbMax.x; mMesh.aabbMax.z = mountainMeshHandle->aabbMax.z;
                mountainMeshHandle.reset();
            }

            auto& mMat = registry.get<MaterialComponent>(mountainEntity);
            if (mountainAlbedoHandle && mountainAlbedoHandle->state == AssetState::Ready) { mMat.setTexture(PBR_ALBEDO_TEX, mountainAlbedoHandle->textureIndex.load()); mountainAlbedoHandle.reset(); }
            if (mountainNormalHandle && mountainNormalHandle->state == AssetState::Ready) { mMat.setTexture(PBR_NORMAL_TEX, mountainNormalHandle->textureIndex.load()); mountainNormalHandle.reset(); }

            // --- ГОРА (Карта высот и Вокселизация) ---
            if (mountainHeightmapHandle && mountainHeightmapHandle->state == AssetState::Ready) {
                auto& mMesh = registry.get<MeshComponent>(mountainEntity);
                mMat.setTexture(PBR_HEIGHT_TEX, mountainHeightmapHandle->textureIndex.load());
                mMesh.heightmapTexIdx = mountainHeightmapHandle->textureIndex.load();

                // Устанавливаем высоту горы в метрах
                float TARGET_MOUNTAIN_HEIGHT_METERS = 300.0f;
                mMesh.aabbMin.y = 0.0f; 
                mMesh.aabbMax.y = TARGET_MOUNTAIN_HEIGHT_METERS;    
                mMat.setFloat(PBR_HEIGHT_SCALE, TARGET_MOUNTAIN_HEIGHT_METERS);
                
                m_heightmapTex = mountainHeightmapHandle->texture.get();
                
                // 1. Импортируем DX12 текстуру в CUDA пространство
                m_cudaTexObject = engine->cuda->importDx12Texture(
                    m_heightmapTex->getSharedHandle(),
                    m_heightmapTex->getAllocationSize(),
                    m_heightmapTex->getWidth(),
                    m_heightmapTex->getHeight(),
                    m_heightmapTex->getMipLevels(),
                    m_heightmapTex->getFormat(),
                    &m_cudaExtMem,
                    &m_cudaMipArray
                );

                // 2. Передаем в SvoManager как Глобальный Фолбэк!
                engine->svoManager->setGlobalFallback(
				    m_cudaTexObject, 
				    mountainHeightmapHandle->textureIndex.load(), 
				    TARGET_MOUNTAIN_HEIGHT_METERS // <-- Передаем масштаб!
				);
                
                // 3. Запускаем вокселизатор
                compute::svo::VoxelizeOptions opts{};
                auto& mountainTf = registry.get<transform>(mountainEntity);
                opts.worldMinX = mountainTf.position.x + mMesh.aabbMin.x; opts.worldMaxX = mountainTf.position.x + mMesh.aabbMax.x;
                opts.worldMinY = mountainTf.position.y + mMesh.aabbMin.y; opts.worldMaxY = mountainTf.position.y + mMesh.aabbMax.y;
                opts.worldMinZ = mountainTf.position.z + mMesh.aabbMin.z; opts.worldMaxZ = mountainTf.position.z + mMesh.aabbMax.z;
                opts.heightmapWidth  = m_heightmapTex->getWidth(); opts.heightmapHeight = m_heightmapTex->getHeight();

                if (m_cudaTexObject) {
                    std::cout << "[Scene] Starting async heightmap voxelization...\n";
                    engine->voxelizer->voxelizeHeightmap(m_cudaTexObject, opts, [this]() {
                        std::cout << "[Scene] Voxelization complete!\n";
                        CUDA_CHECK(cuStreamSynchronize(engine->cuda->getAsyncStream()));
                    });
                }

                mountainHeightmapHandle.reset();
            }

            // --- СПАВН ЧАСТИЦ (Когда ландшафт готов) ---
            auto& mMesh = registry.get<MeshComponent>(mountainEntity);
            if (!m_particlesSpawned && m_heightmapTex && mMesh.indexCount > 0 && mMesh.aabbMax.y > mMesh.aabbMin.y) {
                
                // Проверяем, что SvoManager успешно принял текстуру
                CUtexObject globalFallback = engine->svoManager->getGlobalHeightmapCuda();
                if (globalFallback != 0) {
                    auto& mountainTf = registry.get<transform>(mountainEntity);
                    float terrainScale = mMesh.aabbMax.y - mMesh.aabbMin.y; 
                    
                    DirectX::XMFLOAT3 terrainAabbMin = { mountainTf.position.x + mMesh.aabbMin.x, mountainTf.position.y + mMesh.aabbMin.y, mountainTf.position.z + mMesh.aabbMin.z };
                    DirectX::XMFLOAT3 terrainAabbMax = { mountainTf.position.x + mMesh.aabbMax.x, mountainTf.position.y + mMesh.aabbMax.y, mountainTf.position.z + mMesh.aabbMax.z };
                    DirectX::XMFLOAT3 spawnMin = { terrainAabbMin.x, terrainAabbMax.y + 10.0f, terrainAabbMin.z };
                    DirectX::XMFLOAT3 spawnMax = { terrainAabbMax.x, terrainAabbMax.y + 150.0f, terrainAabbMax.z };

                    engine->particles->spawnCudaEmitter(
                        registry, 
                        1000000, 
                        spawnMin, spawnMax, 0.05f,
                        globalFallback, // Берем текстуру из SvoManager!
                        terrainAabbMin, terrainAabbMax, terrainScale
                    );
                    m_particlesSpawned = true;
                }
            }
        }

        // ==========================================
        // ЛОГИКА АНИМАЦИЙ
        // ==========================================
        void updateAnimations(float deltaTime) {
            // Анимация куба
            if (g_enableRotation.asBool()) {
                auto& tf = registry.get<transform>(myCubeEntity);
                tf.rotation.y += g_rotationSpeed.asFloat();
                tf.rotation.x += g_rotationSpeed.asFloat() * 0.5f; 
            }

            auto& cubeMesh = registry.get<MeshComponent>(myCubeEntity);
            cubeMesh.pipeline = (g_drawMode.asEnum() == 0) ? RenderPipeline::ClassicIA : RenderPipeline::BindlessTessellation;

            // Анимация шлема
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
            
            // Временно: Очищаем локальные ресурсы CUDA. 
            // Когда мы перенесем importDx12Texture внутрь SvoManager, эти строки можно будет удалить.
            if (m_cudaTexObject) cuTexObjectDestroy(m_cudaTexObject);
            if (m_cudaMipArray) cuMipmappedArrayDestroy(m_cudaMipArray);
            if (m_cudaExtMem) cuDestroyExternalMemory(m_cudaExtMem);
        }

        void update(float deltaTime) override {
            // 1. Обновляем камеру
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

            // 2. Обрабатываем асинхронную загрузку объектов
            processAsyncPopins();

            // 3. Обновляем анимации
            updateAnimations(deltaTime);

            // 4. Обновляем историю трансформаций для интерполяции/TAA
            auto view = registry.view<transform>();
            for (auto entity : view) {
                registry.get<transform>(entity).updateHistory();
            }
        }
    };
}