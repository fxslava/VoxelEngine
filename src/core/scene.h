#pragma once
#include "core/iScene.h"
#include "core/components.h"
#include "core/camera.h"

#include "core/debugVariable.h"
#include "core/debugRegistry.h"

static core::DebugVariable g_rotationSpeed("r_rotSpeed", 0.01f, "Speed of cube rotation");
static core::DebugVariable g_enableRotation("r_enableRotation", true, "Toggle cube animation");
static core::DebugVariable g_drawMode("r_drawMode", 
    core::EnumData{ 0, { "Classic IA Cube", "Compute Tessellated (Bindless)" } }, 
    "Select which cube to draw"
);

namespace core {
    class TestScene : public iScene {
    private:
        camera mainCamera;
        entt::entity myCubeEntity;

    public:
        void init(AssetManager& resMgr) override {
            mainCamera.setPosition(0.0f, 1.5f, -3.0f);
            mainCamera.lookAt(0.0f, 0.0f, 0.0f);
            mainCamera.setPerspective(3.141592654f / 4.0f, 1280.0f / 720.0f, 0.1f, 100.0f);

            auto camEntity = registry.create();
            registry.emplace<CameraComponent>(camEntity, CameraComponent{mainCamera, true});

            myCubeEntity = registry.create();
            registry.emplace<transform>(myCubeEntity, transform{ {0,0,0}, {0,0,0}, {1,1,1} });
            
            auto texAsset = resMgr.getAsset("sys://textures/fallback");
            registry.emplace<MaterialComponent>(myCubeEntity, MaterialComponent{texAsset->textureIndex.load()});
            
            auto meshAsset = resMgr.getAsset("sys://meshes/cube");
            
            MeshComponent cubeMesh{};
            cubeMesh.vbSrvIndex = meshAsset->vbIndex.load();
            cubeMesh.ibSrvIndex = meshAsset->ibIndex.load();
            cubeMesh.indexCount = meshAsset->indexCount;
            cubeMesh.vbView = meshAsset->vbView;
            cubeMesh.ibView = meshAsset->ibView;
            cubeMesh.pipeline = RenderPipeline::ClassicIA;
            
            registry.emplace<MeshComponent>(myCubeEntity, cubeMesh);
        }

        void update(float deltaTime) override {
            if (g_enableRotation.asBool()) {
                auto& tf = registry.get<transform>(myCubeEntity);
                tf.rotation.y += g_rotationSpeed.asFloat();
                tf.rotation.x += g_rotationSpeed.asFloat() * 0.5f; 
            }

            auto& mesh = registry.get<MeshComponent>(myCubeEntity);
            if (g_drawMode.asEnum() == 0) {
                mesh.pipeline = RenderPipeline::ClassicIA;
            } else {
                mesh.pipeline = RenderPipeline::BindlessTessellation;
            }
        }
    };
}