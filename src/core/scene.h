#pragma once
#include "core/iScene.h"
#include "core/components.h"
#include "core/camera.h"

#include "core/debugVariable.h"
#include "core/debugRegistry.h"
#include <memory>

// --- ПЕРЕМЕННЫЕ ДЛЯ КУБА ---
static core::DebugVariable g_rotationSpeed("r_rotSpeed", 0.01f, "Speed of cube rotation");
static core::DebugVariable g_enableRotation("r_enableRotation", true, "Toggle cube animation");
static core::DebugVariable g_drawMode("r_drawMode", 
    core::EnumData{ 0, { "Classic IA Cube", "Compute Tessellated (Bindless)" } }, 
    "Select which cube to draw"
);

// --- ПЕРЕМЕННЫЕ ДЛЯ ШЛЕМА [NEW] ---
static core::DebugVariable g_helmetScale("r_helmetScale", 1.5f, "Scale of the helmet");
static core::DebugVariable g_helmetRotSpeed("r_helmetRotSpeed", 0.01f, "Speed of helmet rotation");
static core::DebugVariable g_enableHelmetRotation("r_enableHelmetRot", true, "Toggle helmet animation");

namespace core {
    class TestScene : public iScene {
    private:
        camera mainCamera;
        entt::entity myCubeEntity;
        
        entt::entity helmetEntity;
        std::shared_ptr<AssetHandle> helmetMeshHandle;
        std::shared_ptr<AssetHandle> helmetTexHandle;

    public:
        void init(AssetManager& resMgr) override {
            mainCamera.setPosition(0.0f, 1.5f, -3.0f);
            mainCamera.lookAt(0.0f, 0.0f, 0.0f);
            mainCamera.setPerspective(3.141592654f / 4.0f, 1280.0f / 720.0f, 0.1f, 100.0f);

            auto camEntity = registry.create();
            registry.emplace<CameraComponent>(camEntity, CameraComponent{mainCamera, true});

            // --- КУБ ---
            myCubeEntity = registry.create();
            registry.emplace<transform>(myCubeEntity, transform{ {-1.5f, 0.0f, 0.0f}, {0,0,0}, {1,1,1} });
            
            auto fallbackTex = resMgr.getAsset("sys://textures/fallback");
            registry.emplace<MaterialComponent>(myCubeEntity, MaterialComponent{fallbackTex->textureIndex.load()});
            
            auto cubeAsset = resMgr.getAsset("sys://meshes/cube");
            MeshComponent cubeMesh{};
            cubeMesh.vbSrvIndex = cubeAsset->vbIndex.load();
            cubeMesh.ibSrvIndex = cubeAsset->ibIndex.load();
            cubeMesh.indexCount = cubeAsset->indexCount;
            cubeMesh.vbView = cubeAsset->vbView;
            cubeMesh.ibView = cubeAsset->ibView;
            cubeMesh.pipeline = RenderPipeline::ClassicIA;
            registry.emplace<MeshComponent>(myCubeEntity, cubeMesh);

            // --- ШЛЕМ ---
            helmetEntity = registry.create();
            // Начальный скейл теперь берем из переменной
            float initialScale = g_helmetScale.asFloat();
            registry.emplace<transform>(helmetEntity, transform{ {1.5f, 0.0f, 0.0f}, {0.0f, 3.14f, 0.0f}, {initialScale, initialScale, initialScale} }); 

            registry.emplace<MaterialComponent>(helmetEntity, MaterialComponent{fallbackTex->textureIndex.load()});

            MeshComponent helmetMeshComp{};
            helmetMeshComp.pipeline = RenderPipeline::ClassicIA;
            registry.emplace<MeshComponent>(helmetEntity, helmetMeshComp);

            helmetMeshHandle = resMgr.loadMeshAsync("file://assets/DamagedHelmet.gltf");
            helmetTexHandle = resMgr.loadTextureAsync("file://assets/Default_albedo.jpg"); 
        }

        void update(float deltaTime) override {
            // --- АНИМАЦИЯ КУБА ---
            if (g_enableRotation.asBool()) {
                auto& tf = registry.get<transform>(myCubeEntity);
                tf.rotation.y += g_rotationSpeed.asFloat();
                tf.rotation.x += g_rotationSpeed.asFloat() * 0.5f; 
            }

            auto& cubeMesh = registry.get<MeshComponent>(myCubeEntity);
            if (g_drawMode.asEnum() == 0) {
                cubeMesh.pipeline = RenderPipeline::ClassicIA;
            } else {
                cubeMesh.pipeline = RenderPipeline::BindlessTessellation;
            }

            // --- АНИМАЦИЯ И СКЕЙЛ ШЛЕМА [NEW] ---
            auto& helmetTf = registry.get<transform>(helmetEntity);
            
            // Применяем масштаб из ImGui
            float s = g_helmetScale.asFloat();
            helmetTf.scale = { s, s, s };

            // Применяем вращение
            if (g_enableHelmetRotation.asBool()) {
                helmetTf.rotation.y += g_helmetRotSpeed.asFloat();
            }

            // --- АСИНХРОННЫЙ POP-IN ШЛЕМА ---
            if (helmetMeshHandle && helmetMeshHandle->state == AssetState::Ready) {
                auto& hMesh = registry.get<MeshComponent>(helmetEntity);
                if (hMesh.indexCount != helmetMeshHandle->indexCount) {
                    hMesh.vbSrvIndex = helmetMeshHandle->vbIndex.load();
                    hMesh.ibSrvIndex = helmetMeshHandle->ibIndex.load();
                    hMesh.vbView = helmetMeshHandle->vbView;
                    hMesh.ibView = helmetMeshHandle->ibView;
                    hMesh.indexCount = helmetMeshHandle->indexCount;
                }
            }

            if (helmetTexHandle && helmetTexHandle->state == AssetState::Ready) {
                auto& hMat = registry.get<MaterialComponent>(helmetEntity);
                hMat.textureIndex = helmetTexHandle->textureIndex.load();
            }
        }
    };
}