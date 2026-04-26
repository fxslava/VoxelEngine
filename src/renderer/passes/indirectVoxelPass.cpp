#include "renderer/passes/indirectVoxelPass.h"
#include "renderer/vertex.h"
#include "iRenderPipeline.h"
#include "renderer/renderContracts.h"
#include "rhi/pipeline/commandSignatureBuilder.h"
#include "core/logger.h"
#include "core/debugVariable.h"

static core::DebugVariable g_renderSmoothMesh("r_voxelSmoothMesh", false, "Toggle between smooth mesh and voxel shells");

namespace renderer {

    IndirectVoxelPass::IndirectVoxelPass(compute::render::VoxelRenderManager* voxelRenderer) : iRenderPass("IndirectVoxelPass"), voxelManager(voxelRenderer) {}

    bool IndirectVoxelPass::isEnabled() const {
        return voxelManager != nullptr && voxelManager->isDataReady();
    }

    void IndirectVoxelPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        rootSignature = globalRS;

        std::wstring shaderPath = core::getAssetFullPath(L"shaders/voxel_shell.hlsl"); 
        
        // 1. PSO для инстансов (без Input Layout)
        shellPSO = pManager->getGraphicsPSO("VoxelShellPSO",
            { shaderPath, L"VSMain", L"vs_6_2", {} },
            { shaderPath, L"PSMain", L"ps_6_2", {} },
            {}, 
            { DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R16G16_FLOAT }, 
            device->getDepthFormat()
        );

        // 2. [НОВОЕ] PSO для классического меша (с Input Layout)
        std::vector<D3D12_INPUT_ELEMENT_DESC> meshInputLayout = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 0,  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 36, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TANGENT",  0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 48, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }
        };

        shellMeshPSO = pManager->getGraphicsPSO("VoxelShellMeshPSO",
            { shaderPath, L"VSMainMesh", L"vs_6_2", {} },
            { shaderPath, L"PSMain", L"ps_6_2", {} },
            meshInputLayout, 
            { DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R16G16_FLOAT }, 
            device->getDepthFormat()
        );

        shaderPath = core::getAssetFullPath(L"shaders/voxel_tile.hlsl"); 
        
        tilePSO = pManager->getGraphicsPSO("VoxelTilePSO",
            { shaderPath, L"VSMain", L"vs_6_2", {} },
            { shaderPath, L"PSMain", L"ps_6_2", {} },
            {}, 
            { 
                DXGI_FORMAT_R8G8B8A8_UNORM,    
                DXGI_FORMAT_R8G8B8A8_UNORM,    
                DXGI_FORMAT_R8G8B8A8_UNORM,    
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                DXGI_FORMAT_R16G16_FLOAT       
            }, 
            device->getDepthFormat()
        );

        cmdSigDrawInstanced = rhi::commandSignatureBuilder()
            .addDrawInstanced() 
            .build(device->getNativeDevice());

        cmdSigDrawIndexedInstanced = rhi::commandSignatureBuilder()
            .addDrawIndexedInstanced() 
            .build(device->getNativeDevice());

        LOG_INFO("IndirectVoxelPass initialized successfully.");
    }

    void IndirectVoxelPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        struct VoxelData {
            rgResourceHandle shellArgs[compute::svo::SVO_MAX_LODS];
            rgResourceHandle shellInstances[compute::svo::SVO_MAX_LODS];
            rgResourceHandle tileArgs;
            rgResourceHandle tileInstances;
            
            rgResourceHandle albedo;
            rgResourceHandle normal;
            rgResourceHandle emissive;
            rgResourceHandle worldPos;
            rgResourceHandle velocity;
            rgResourceHandle depth;
        };

        graph.addPass<VoxelData>("Render_Voxel_Shells_And_Tiles",
            [&](rgBuilder& builder, VoxelData& data) {
                rhi::gpuBuffer* tileArgsBuf = voxelManager->getDxTileArgs();
                rhi::gpuBuffer* tileInstBuf = voxelManager->getDxTileInstance();

                data.tileArgs = builder.importResource("TileIndirectArgs", tileArgsBuf, tileArgsBuf->getState());
                data.tileInstances = builder.importResource("TileInstances", tileInstBuf, tileInstBuf->getState());

                builder.readIndirect(data.tileArgs);
                builder.readCompute(data.tileInstances);

                for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                    rhi::gpuBuffer* shellArgsBuf = voxelManager->getDxShellArgs(lod);
                    rhi::gpuBuffer* shellInstBuf = voxelManager->getDxShellInstances(lod);

                    data.shellArgs[lod] = builder.importResource(
                        "ShellIndirectArgs_LOD" + std::to_string(lod), shellArgsBuf, shellArgsBuf->getState());
                        
                    data.shellInstances[lod] = builder.importResource(
                        "ShellInstances_LOD" + std::to_string(lod), shellInstBuf, shellInstBuf->getState());

                    builder.readIndirect(data.shellArgs[lod]);     
                    builder.readCompute(data.shellInstances[lod]); 
                }

                data.albedo = builder.getTexture("GBuffer_Albedo");
                data.normal = builder.getTexture("GBuffer_Normal");
                data.emissive = builder.getTexture("GBuffer_Emissive");
                data.worldPos = builder.getTexture("GBuffer_WorldPos");
                data.velocity = builder.getTexture("GBuffer_Velocity");
                data.depth = builder.getTexture("MainDepth");

                builder.writeRenderTarget(data.albedo, false);
                builder.writeRenderTarget(data.normal, false);
                builder.writeRenderTarget(data.emissive, false);
                builder.writeRenderTarget(data.worldPos, false);
                builder.writeRenderTarget(data.velocity, false);
                builder.writeDepthStencil(data.depth, false); 
            },
            [this, ctx](const VoxelData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(rootSignature);
                cmdList.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());
                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

                DirectX::XMFLOAT2 jitter = { 0.0f, 0.0f };
                if (g_taaEnabled.asBool()) {
                    jitter = core::getJitter(ctx.absoluteFrameCount, ctx.renderWidth, ctx.renderHeight);
                }
                
                DirectX::XMMATRIX jitteredProj = ctx.projMatrix;
                jitteredProj.r[2].m128_f32[0] += jitter.x; 
                jitteredProj.r[2].m128_f32[1] += jitter.y;

                // ==========================================
                // БИНДИНГ ДАННЫХ ВОКСЕЛЬНОГО МИРА (b4)
                // ==========================================
                auto config = voxelManager->getWorldConfig();
                VoxelWorldData voxelData = {};
                voxelData.gridDimensionsX = config.gridX;
                voxelData.gridDimensionsY = config.gridY;
                voxelData.gridDimensionsZ = config.gridZ;
                voxelData.voxelPageSize   = 32;
                voxelData.worldMin        = config.worldMin;
                voxelData.voxelSize       = config.getVoxelSizeX();
                ctx.bindVoxelWorldData(cmdList, voxelData);

                // ==========================================
                // ЭТАП 1: ОТРИСОВКА ТАЙЛОВ (ПАТЧИ 32x32)
                // ==========================================
                cmdList.setPipelineState(tilePSO.Get());
                
                // 1. Биндинг Материала для Тайлов (b2)
                MaterialData tileMat = {};
                tileMat.albedoColor = { 0.4f, 0.4f, 0.4f, 1.0f }; // Базовый цвет камня
                tileMat.roughness = 0.95f;
                tileMat.metallic = 0.0f;
                tileMat.heightTexIdx = voxelManager->getHeightmapSrvIndex(); // Текстура из SVO
                tileMat.heightScale = voxelManager->getHeightmapScale();     // Скейл из SVO
                ctx.bindMaterialData(cmdList, tileMat);

                // 2. Биндинг Сцены (b1)
                DirectX::XMMATRIX tileModelMat = voxelManager->getWorldMatrix(0); 
                SceneData tileSceneData = {};
                tileSceneData.model = DirectX::XMMatrixTranspose(tileModelMat);
                tileSceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                tileSceneData.proj  = DirectX::XMMatrixTranspose(jitteredProj);
                tileSceneData.mvp   = DirectX::XMMatrixTranspose(tileModelMat * ctx.viewMatrix * jitteredProj);
                tileSceneData.prevMvp = DirectX::XMMatrixTranspose(tileModelMat * ctx.prevViewMatrix * ctx.prevProjMatrix);
                tileSceneData.jitter = jitter;
                ctx.bindSceneData(cmdList, tileSceneData);

                // 3. Push Constants (b0)
                PushConstants tileConstants = {};
                tileConstants.vbIdx = voxelManager->getTileSrvIndex();      
                tileConstants.extraData = 0; // БОЛЬШЕ НЕ ИСПОЛЬЗУЕМ ДЛЯ ВЫСОТЫ
                cmdList.pushGraphicsConstants(tileConstants);

                cmdList.getGraphicsCommandList()->IASetIndexBuffer(voxelManager->getPatchIndexBufferView());

                gpuResource* tileArgBuf = rgCtx.getResource(data.tileArgs);
                cmdList.executeIndirect(cmdSigDrawIndexedInstanced.Get(), 1, tileArgBuf, 0);

                // ==========================================
                // ЭТАП 2: ОТРИСОВКА SHELL ВОКСЕЛЕЙ ИЛИ СГЛАЖЕННОГО МЕША
                // ==========================================
                
                // Настраиваем дефолтный материал для вокселей
                MaterialData shellMat = {};
                shellMat.albedoColor = { 0.8f, 0.8f, 0.8f, 1.0f };
                shellMat.roughness = 0.8f;
                shellMat.metallic = 0.0f;
                ctx.bindMaterialData(cmdList, shellMat);

                for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                    DirectX::XMMATRIX modelMat = voxelManager->getWorldMatrix(lod); 
                    
                    SceneData sceneData = {};
                    sceneData.model = DirectX::XMMatrixTranspose(modelMat);
                    sceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                    sceneData.proj  = DirectX::XMMatrixTranspose(jitteredProj);
                    sceneData.mvp = DirectX::XMMatrixTranspose(modelMat * ctx.viewMatrix * jitteredProj);
                    sceneData.prevMvp = DirectX::XMMatrixTranspose(modelMat * ctx.prevViewMatrix * ctx.prevProjMatrix);
                    sceneData.jitter = jitter;

                    ctx.bindSceneData(cmdList, sceneData);

                    // ПРОВЕРЯЕМ ФЛАГ: Если включен рендер меша и меш доступен
                    if (g_renderSmoothMesh.asBool() && voxelManager->hasSmoothMesh(lod)) {
                        
                        cmdList.setPipelineState(shellMeshPSO.Get());

                        // Подготовка Vertex Buffer View
                        D3D12_VERTEX_BUFFER_VIEW vbView = {};
                        vbView.BufferLocation = voxelManager->getSmoothMeshVB(lod);
                        vbView.StrideInBytes = sizeof(vertex); // 60 байт
                        vbView.SizeInBytes = voxelManager->getSmoothMeshVertexCount(lod) * sizeof(vertex);
                        
                        // Подготовка Index Buffer View
                        D3D12_INDEX_BUFFER_VIEW ibView = {};
                        ibView.BufferLocation = voxelManager->getSmoothMeshIB(lod);
                        ibView.Format = DXGI_FORMAT_R32_UINT; // Предполагается формат u32 для индексов
                        ibView.SizeInBytes = voxelManager->getSmoothMeshIndexCount(lod) * sizeof(uint32_t);

                        cmdList.getGraphicsCommandList()->IASetVertexBuffers(0, 1, &vbView);
                        cmdList.getGraphicsCommandList()->IASetIndexBuffer(&ibView);

                        // Отрисовка
                        cmdList.getGraphicsCommandList()->DrawIndexedInstanced(voxelManager->getSmoothMeshIndexCount(lod), 1, 0, 0, 0);

                    } else {
                        // ОРИГИНАЛЬНЫЙ РЕНДЕР ИНСТАНСОВ ВОКСЕЛЕЙ
                        cmdList.setPipelineState(shellPSO.Get());
                        cmdList.getGraphicsCommandList()->IASetIndexBuffer(nullptr);

                        PushConstants constants = {};
                        constants.vbIdx = voxelManager->getShellSrvIndex(lod);
                        constants.chunkId = 0; 
                        constants.extraData = 0;
                        cmdList.pushGraphicsConstants(constants);

                        gpuResource* argBuf = rgCtx.getResource(data.shellArgs[lod]);
                        cmdList.executeIndirect(cmdSigDrawInstanced.Get(), 1, argBuf, 0);
                    }
                }
            }
        );
    }

    void IndirectVoxelPass::destroy() {
        shellPSO.Reset();
        shellMeshPSO.Reset(); // Не забыть очистить
        tilePSO.Reset();
        cmdSigDrawInstanced.Reset();
        cmdSigDrawIndexedInstanced.Reset();
        LOG_INFO("IndirectVoxelPass destroyed.");
    }
}