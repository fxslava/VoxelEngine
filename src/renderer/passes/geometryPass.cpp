#include "renderer/passes/geometryPass.h"
#include "renderer/vertex.h"
#include "renderer/renderContracts.h"
#include "scene/transform.h"
#include "core/debugVariable.h"
#include <vector>

extern core::DebugVariable g_taaEnabled;

namespace renderer {

    void GeometryPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        rootSignature = globalRS;

        std::wstring shaderPath = core::getAssetFullPath(L"shaders/pbr.hlsl"); 

        rhi::ShaderDesc vsDescIA = { shaderPath, L"VSMain_IA", L"vs_6_2", {} };
        rhi::ShaderDesc vsDescBindless = { shaderPath, L"VSMain_Bindless", L"vs_6_2", {} };
        rhi::ShaderDesc psDesc = { shaderPath, L"PSMain", L"ps_6_2", {} };

        std::vector<D3D12_INPUT_ELEMENT_DESC> inputElementDescs = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TANGENT",  0, DXGI_FORMAT_R32G32B32_FLOAT,    0, D3D12_APPEND_ALIGNED_ELEMENT, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }
        };

        std::vector<DXGI_FORMAT> rtvFormats = { 
            DXGI_FORMAT_R8G8B8A8_UNORM,    // Albedo
            DXGI_FORMAT_R8G8B8A8_UNORM,    // Normal
            DXGI_FORMAT_R8G8B8A8_UNORM,    // Emissive+AO
            DXGI_FORMAT_R32G32B32A32_FLOAT,// WorldPos
            DXGI_FORMAT_R16G16_FLOAT       // Velocity
        };

        classicPSO = pManager->getGraphicsPSO(
            "ClassicGeometryPSO",   
            vsDescIA,               
            psDesc,                 
            inputElementDescs,      
            rtvFormats,             
            device->getDepthFormat()
        );

        bindlessPSO = pManager->getGraphicsPSO(
            "BindlessGeometryPSO",
            vsDescBindless,       
            psDesc,               
            {},                   
            rtvFormats,
            device->getDepthFormat()
        );
    }

    void GeometryPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        struct GeomData { 
            rgResourceHandle albedo; 
            rgResourceHandle normal; 
            rgResourceHandle emissiveAO;
            rgResourceHandle worldPos;
            rgResourceHandle velocity;
            rgResourceHandle tessellatedVerts; 
        };
        
        graph.addPass<GeomData>("Geometry_Pass",
            [&](rgBuilder& builder, GeomData& data) {
                textureDesc albedoDesc = textureDesc::renderTarget(ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R8G8B8A8_UNORM, 0.1f, 0.1f, 0.1f, 1.0f);
                textureDesc normalDesc = textureDesc::renderTarget(ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R8G8B8A8_UNORM, 0.0f, 0.0f, 0.0f, 1.0f);
                textureDesc emissiveDesc = textureDesc::renderTarget(ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R8G8B8A8_UNORM, 0.0f, 0.0f, 0.0f, 1.0f);
                textureDesc worldPosDesc = textureDesc::renderTarget(ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R32G32B32A32_FLOAT, 0.0f, 0.0f, 0.0f, 1.0f);
                textureDesc velDesc = textureDesc::renderTarget(ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R16G16_FLOAT, 0.0f, 0.0f, 0.0f, 0.0f);

                data.albedo = builder.createTexture("GBuffer_Albedo", albedoDesc);
                data.normal = builder.createTexture("GBuffer_Normal", normalDesc);
                data.emissiveAO = builder.createTexture("GBuffer_Emissive", emissiveDesc);
                data.worldPos = builder.createTexture("GBuffer_WorldPos", worldPosDesc);
                data.velocity = builder.createTexture("GBuffer_Velocity", velDesc);
                
                builder.writeRenderTarget(data.albedo);
                builder.writeRenderTarget(data.normal);
                builder.writeRenderTarget(data.emissiveAO);
                builder.writeRenderTarget(data.worldPos);
                builder.writeRenderTarget(data.velocity);
                
                data.tessellatedVerts = builder.getBuffer("TessellatedCube");
                builder.readCompute(data.tessellatedVerts); 
            },
            [this, ctx](const GeomData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(rootSignature);

                D3D12_VIEWPORT renderVP = { 0.0f, 0.0f, (float)ctx.renderWidth, (float)ctx.renderHeight, 0.0f, 1.0f };
                D3D12_RECT renderRect = { 0, 0, (LONG)ctx.renderWidth, (LONG)ctx.renderHeight };
                cmdList.getGraphicsCommandList()->RSSetViewports(1, &renderVP);
                cmdList.getGraphicsCommandList()->RSSetScissorRects(1, &renderRect);

                // [NEW] Один вызов вместо четырех магических таблиц!
                cmdList.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());

                D3D12_CPU_DESCRIPTOR_HANDLE rtvAlbedo = rgCtx.getRtv(data.albedo);
                D3D12_CPU_DESCRIPTOR_HANDLE rtvNormal = rgCtx.getRtv(data.normal);
                D3D12_CPU_DESCRIPTOR_HANDLE rtvEmissive = rgCtx.getRtv(data.emissiveAO);
                D3D12_CPU_DESCRIPTOR_HANDLE rtvWorldPos = rgCtx.getRtv(data.worldPos);
                D3D12_CPU_DESCRIPTOR_HANDLE rtvVelocity = rgCtx.getRtv(data.velocity);

                D3D12_CPU_DESCRIPTOR_HANDLE nativeRTVs[] = { rtvAlbedo, rtvNormal, rtvEmissive, rtvWorldPos, rtvVelocity };
                descriptorHandle dsvHandle = ctx.device->getDsvHandle();
                
                cmdList.getGraphicsCommandList()->OMSetRenderTargets(5, nativeRTVs, FALSE, &dsvHandle.cpuHandle);

                const float clearColor[] = { 0.1f, 0.1f, 0.1f, 1.0f };
                const float clearZero[] = { 0.0f, 0.0f, 0.0f, 1.0f };
                const float clearVelocity[] = { 0.0f, 0.0f, 0.0f, 0.0f };
                cmdList.getGraphicsCommandList()->ClearRenderTargetView(rtvAlbedo, clearColor, 0, nullptr);
                cmdList.getGraphicsCommandList()->ClearRenderTargetView(rtvNormal, clearZero, 0, nullptr);
                cmdList.getGraphicsCommandList()->ClearRenderTargetView(rtvEmissive, clearZero, 0, nullptr);
                cmdList.getGraphicsCommandList()->ClearRenderTargetView(rtvWorldPos, clearZero, 0, nullptr);
                cmdList.getGraphicsCommandList()->ClearRenderTargetView(rtvVelocity, clearVelocity, 0, nullptr);
                cmdList.clearDepthStencil(dsvHandle, 1.0f, 0);

                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

                auto view = ctx.registry->view<core::transform, core::MeshComponent, core::MaterialComponent>();
                
                PushConstants constants;
                constants.chunkId = 0; constants.materialId = 0; constants.extraData = 0;

                DirectX::XMFLOAT2 jitter = { 0.0f, 0.0f };
                if (g_taaEnabled.asBool()) {
                    jitter = core::getJitter(ctx.absoluteFrameCount, ctx.renderWidth, ctx.renderHeight);
                }
                
                DirectX::XMMATRIX jitteredProj = ctx.projMatrix;
                jitteredProj.r[2].m128_f32[0] += jitter.x; 
                jitteredProj.r[2].m128_f32[1] += jitter.y;

                // --- CLASSIC IA ---
                cmdList.setPipelineState(classicPSO.Get());
                for (auto entity : view) {
                    auto& mesh = view.get<core::MeshComponent>(entity);
                    if (mesh.pipeline != core::RenderPipeline::ClassicIA) continue;

                    auto& tf = view.get<core::transform>(entity);
                    auto& mat = view.get<core::MaterialComponent>(entity);

                    // 1. Формируем системные данные (Чистая C++ структура)
                    SceneData sceneData;
                    sceneData.model = DirectX::XMMatrixTranspose(tf.currentMatrix);
                    sceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                    sceneData.proj  = DirectX::XMMatrixTranspose(jitteredProj);
                    sceneData.mvp   = DirectX::XMMatrixTranspose(tf.currentMatrix * ctx.viewMatrix * jitteredProj);

                    // [NEW] Считаем матрицу прошлого кадра (БЕЗ Jitter-а прошлого кадра, для стабильности!)
                    sceneData.prevMvp = DirectX::XMMatrixTranspose(tf.previousMatrix * ctx.prevViewMatrix * ctx.prevProjMatrix);
                    sceneData.jitter  = jitter;

                    // [МАГИЯ ЗДЕСЬ] Делегируем всю низкоуровневую грязь контексту!
                    ctx.bindSceneData(cmdList, sceneData);
                    ctx.bindMaterial(cmdList, mat);

                    // 2. Отправляем Push Константы
                    PushConstants constants = {};
                    constants.vbIdx = 0; 
                    cmdList.pushGraphicsConstants(constants);

                    // 3. Рисуем
                    cmdList.getGraphicsCommandList()->IASetVertexBuffers(0, 1, &mesh.vbView);
                    cmdList.getGraphicsCommandList()->IASetIndexBuffer(&mesh.ibView);
                    cmdList.getGraphicsCommandList()->DrawIndexedInstanced(mesh.indexCount, 1, 0, 0, 0);
                }

                // --- BINDLESS TESSELLATION ---
                cmdList.setPipelineState(bindlessPSO.Get());
                for (auto entity : view) {
                    auto& mesh = view.get<core::MeshComponent>(entity);
                    if (mesh.pipeline != core::RenderPipeline::BindlessTessellation) continue;

                    auto& tf = view.get<core::transform>(entity);
                    auto& mat = view.get<core::MaterialComponent>(entity);

                    SceneData sceneData;
                    sceneData.model = DirectX::XMMatrixTranspose(tf.currentMatrix);
                    sceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                    sceneData.proj  = DirectX::XMMatrixTranspose(jitteredProj);
                    sceneData.mvp   = DirectX::XMMatrixTranspose(tf.currentMatrix * ctx.viewMatrix * jitteredProj);

                    // [NEW] Считаем матрицу прошлого кадра (БЕЗ Jitter-а прошлого кадра, для стабильности!)
                    sceneData.prevMvp = DirectX::XMMatrixTranspose(tf.previousMatrix * ctx.prevViewMatrix * ctx.prevProjMatrix);
                    sceneData.jitter  = jitter;

                    // [И СНОВА МАГИЯ]
                    ctx.bindSceneData(cmdList, sceneData);
                    ctx.bindMaterial(cmdList, mat);

                    PushConstants constants = {};
                    constants.vbIdx = rgCtx.getSrv(data.tessellatedVerts).index;
                    cmdList.pushGraphicsConstants(constants);

                    cmdList.drawInstanced(144, 1, 0, 0);
                }
            }
        );
    }

    void GeometryPass::destroy() {
        classicPSO.Reset();
        bindlessPSO.Reset();
    }
}