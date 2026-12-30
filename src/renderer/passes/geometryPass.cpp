#include "renderer/passes/geometryPass.h"
#include "renderer/vertex.h"
#include "renderer/terrainDiagnostics.h"
#include "assets/materialLibrary.h"
#include "core/pageIdFeedback.h"
#include "core/renderContracts.h"
#include "scene/sceneComponents.h"
#include "scene/transform.h"
#include "core/debugVariable.h"
#include <vector>

extern core::DebugVariable g_taaEnabled;

namespace renderer {
    void GeometryPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        rootSignature = globalRS;
        if(traceTerrainDepth())
            clearOwnerDepth=pManager->getComputePSO("TraceOwnerDepthClear",
                {core::getAssetFullPath(L"shaders/w6Feedback.hlsl"),L"ClearOwnerDepth",L"cs_6_2",{}});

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
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            DXGI_FORMAT_R16G16_FLOAT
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

        classicWireframePSO = pManager->getGraphicsPSO(
            "ClassicGeometryWireframePSO",
            vsDescIA,
            psDesc,
            inputElementDescs,
            rtvFormats,
            device->getDepthFormat(),
            rhi::RenderStateDesc::Wireframe()
        );

        bindlessWireframePSO = pManager->getGraphicsPSO(
            "BindlessGeometryWireframePSO",
            vsDescBindless,
            psDesc,
            {},
            rtvFormats,
            device->getDepthFormat(),
            rhi::RenderStateDesc::Wireframe()
        );
    }

    void GeometryPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        struct GeomData {
            rgResourceHandle albedo;
            rgResourceHandle normal;
            rgResourceHandle emissiveAO;
            rgResourceHandle worldPos;
            rgResourceHandle velocity;
            rgResourceHandle depth;
            rgResourceHandle tessellatedVerts;
            rgResourceHandle ownerDepth;
        };

        graph.addPass<GeomData>("Geometry_Pass",
            [&](rgBuilder& builder, GeomData& data) {
                textureDesc albedoDesc = textureDesc::renderTarget(ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R8G8B8A8_UNORM, 0.1f, 0.1f, 0.1f, 1.0f);
                textureDesc normalDesc = textureDesc::renderTarget(ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R8G8B8A8_UNORM, 0.0f, 0.0f, 0.0f, 1.0f);
                textureDesc emissiveDesc = textureDesc::renderTarget(ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R8G8B8A8_UNORM, 0.0f, 0.0f, 0.0f, 1.0f);
                // Alpha 0, NOT 1: it is the sky/geometry bit the PageId feedback pass reads.
                // See core::kWorldPosNoGeometry.
                textureDesc worldPosDesc = textureDesc::renderTarget(ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R32G32B32A32_FLOAT,
                                                                     0.0f, 0.0f, 0.0f, core::kWorldPosNoGeometry);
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

                data.depth = builder.importResource("MainDepth", ctx.device->getDepthTexture(),
                                                    ctx.device->getDepthTexture()->getState());
                builder.writeDepthStencil(data.depth, true);

                data.tessellatedVerts = builder.getBuffer("TessellatedCube");
                builder.readCompute(data.tessellatedVerts);
                if(clearOwnerDepth) {
                    data.ownerDepth=builder.createBuffer("TraceOwnerDepth",
                        bufferDesc::structured(2*ctx.renderWidth*ctx.renderHeight,4,true));
                    builder.writeCompute(data.ownerDepth);
                }
            },
            [this, ctx](const GeomData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(rootSignature);

                D3D12_VIEWPORT renderVP = { 0.0f, 0.0f, (float)ctx.renderWidth, (float)ctx.renderHeight, 0.0f, 1.0f };
                D3D12_RECT renderRect = { 0, 0, (LONG)ctx.renderWidth, (LONG)ctx.renderHeight };
                cmdList.getGraphicsCommandList()->RSSetViewports(1, &renderVP);
                cmdList.getGraphicsCommandList()->RSSetScissorRects(1, &renderRect);

                cmdList.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());
                if(clearOwnerDepth) {
                    cmdList.setComputeRootSignature(rootSignature);
                    cmdList.bindComputeBindlessHeaps(ctx.device->getRegistry()->getHeap());
                    cmdList.setPipelineState(clearOwnerDepth.Get());
                    cmdList.pushComputeConstants(PushConstants{ctx.renderWidth,ctx.renderHeight,
                        rgCtx.getUavIndex(data.ownerDepth),0});
                    cmdList.dispatch((ctx.renderWidth+7)/8,(ctx.renderHeight+7)/8,1);
                }

                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

                auto view = ctx.registry->view<core::transform, core::MeshComponent>();

                const auto bindEntityMaterial =
                    [&ctx](d3d12CommandList& list, entt::entity entity) -> bool {
                        if (ctx.materials) {
                            if (const auto* authored =
                                    ctx.registry->try_get<core::MaterialAssetComponent>(entity)) {
                                ctx.bindMaterialData(list, ctx.materials->bake(*authored));
                                return true;
                            }
                        }

                        if (const auto* reflected =
                                ctx.registry->try_get<core::MaterialComponent>(entity)) {
                            ctx.bindMaterial(list, *reflected);
                            return true;
                        }

                        return false;
                    };

                DirectX::XMFLOAT2 jitter = { 0.0f, 0.0f };
                if (g_taaEnabled.asBool()) {
                    jitter = terrainJitter(ctx.absoluteFrameCount, ctx.renderWidth, ctx.renderHeight);
                }

                DirectX::XMMATRIX jitteredProj = ctx.projMatrix;
                jitteredProj.r[2].m128_f32[0] += jitter.x;
                jitteredProj.r[2].m128_f32[1] += jitter.y;

                const bool wireframe = isWireframeMode(ctx.viewMode);

                cmdList.setPipelineState(wireframe ? classicWireframePSO.Get() : classicPSO.Get());
                for (auto entity : view) {
                    auto& mesh = view.get<core::MeshComponent>(entity);
                    if (mesh.pipeline != core::RenderPipeline::ClassicIA || !mesh.indexCount) continue;

                    auto& tf = view.get<core::transform>(entity);

                    SceneData sceneData;
                    sceneData.model = DirectX::XMMatrixTranspose(tf.currentMatrix);
                    sceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                    sceneData.proj  = DirectX::XMMatrixTranspose(jitteredProj);
                    sceneData.mvp   = DirectX::XMMatrixTranspose(tf.currentMatrix * ctx.viewMatrix * jitteredProj);

                    sceneData.prevMvp = DirectX::XMMatrixTranspose(tf.previousMatrix * ctx.prevViewMatrix * ctx.prevProjMatrix);
                    sceneData.jitter  = jitter;

                    ctx.bindSceneData(cmdList, sceneData);
                    if (!bindEntityMaterial(cmdList, entity)) continue;

                    PushConstants constants = {};
                    constants.vbIdx = 0;
                    cmdList.pushGraphicsConstants(constants);

                    cmdList.getGraphicsCommandList()->IASetVertexBuffers(0, 1, &mesh.vbView);
                    cmdList.getGraphicsCommandList()->IASetIndexBuffer(&mesh.ibView);
                    cmdList.drawIndexedInstanced(mesh.indexCount, 1, 0, 0, 0);
                }

                cmdList.setPipelineState(wireframe ? bindlessWireframePSO.Get() : bindlessPSO.Get());
                for (auto entity : view) {
                    auto& mesh = view.get<core::MeshComponent>(entity);
                    if (mesh.pipeline != core::RenderPipeline::BindlessTessellation) continue;

                    auto& tf = view.get<core::transform>(entity);

                    SceneData sceneData;
                    sceneData.model = DirectX::XMMatrixTranspose(tf.currentMatrix);
                    sceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                    sceneData.proj  = DirectX::XMMatrixTranspose(jitteredProj);
                    sceneData.mvp   = DirectX::XMMatrixTranspose(tf.currentMatrix * ctx.viewMatrix * jitteredProj);

                    sceneData.prevMvp = DirectX::XMMatrixTranspose(tf.previousMatrix * ctx.prevViewMatrix * ctx.prevProjMatrix);
                    sceneData.jitter  = jitter;

                    ctx.bindSceneData(cmdList, sceneData);
                    if (!bindEntityMaterial(cmdList, entity)) continue;

                    PushConstants constants = {};
                    constants.vbIdx = rgCtx.getSrvIndex(data.tessellatedVerts);
                    cmdList.pushGraphicsConstants(constants);

                    cmdList.drawInstanced(144, 1, 0, 0);
                }
            }
        );
    }

    void GeometryPass::destroy() {
        classicPSO.Reset();
        bindlessPSO.Reset();
        classicWireframePSO.Reset();
        bindlessWireframePSO.Reset();
    }
}
