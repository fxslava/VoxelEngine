#include "renderer/passes/standardPasses.h"
#include "material/materialPass.h"
#include "renderer/terrainLighting.h"
#include "core/debugVariable.h"
#include "renderer/vertex.h"
#include "core/renderContracts.h"
#include <imgui.h>
#include "imgui_impl_dx12.h"
#include "rhi/dxHelper.h"
#include "rhi/pipeline/shaderReflector.h"
#include <scene/transform.h>

static core::DebugVariable g_viewMode("r_viewMode",
    core::EnumData{ 4, { "Albedo", "Normals", "Emissive / AO", "Depth (WIP)", "Final Lighting", "Velocity" } },
    "Select render target to display"
);

core::DebugVariable g_taaEnabled("r_taa", true, "Enable Temporal Anti-Aliasing");

namespace renderer {
    static bool taaRunsThisFrame(const RenderContext& ctx) {
        return g_taaEnabled.asBool() && !isGBufferDebugMode(ctx.viewMode);
    }

    void ComputeTessellationPass::initialize(graphicsDevice* , ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;
        std::wstring computePath = core::getAssetFullPath(L"shaders/compute_tess.hlsl");

        computeTessPSO = pManager->getComputePSO("TessellationPSO",
            { computePath, L"CSMain", L"cs_6_2", {} }
        );
    }

    void ComputeTessellationPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        struct ComputeData { rgResourceHandle tessellatedVerts; };

        graph.addPass<ComputeData>("Compute_Tessellation",
            [&](rgBuilder& builder, ComputeData& data) {
                data.tessellatedVerts = builder.createBuffer("TessellatedCube", bufferDesc::structured(144, sizeof(vertex)));
                builder.writeCompute(data.tessellatedVerts);
            },
            [this, ctx](const ComputeData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                cmdList.setPipelineState(computeTessPSO.Get());
                cmdList.setComputeRootSignature(globalRootSignature);

                cmdList.bindComputeBindlessHeaps(ctx.device->getRegistry()->getHeap());

                auto meshView = ctx.registry->view<core::MeshComponent>();

                for(auto entity : meshView) {
                    auto& mesh = meshView.get<core::MeshComponent>(entity);

                    if (mesh.pipeline != core::RenderPipeline::BindlessTessellation) {
                        continue;
                    }

                    PushConstants constants = {};
                    constants.vbIdx = mesh.vbSrvIndex;
                    constants.chunkId = mesh.ibSrvIndex;
                    constants.materialId = rgCtx.getUavIndex(data.tessellatedVerts);
                    constants.extraData = 0;

                    cmdList.pushComputeConstants(constants);

                    cmdList.dispatch(1, 1, 1);
                    break;
                }
            }
        );
    }

    void LightingPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;
        std::wstring path = core::getAssetFullPath(L"shaders/lighting.hlsl");

        pso = pManager->getGraphicsPSO("LightingPSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            {},
            { DXGI_FORMAT_R16G16B16A16_FLOAT },
            DXGI_FORMAT_UNKNOWN,
            rhi::RenderStateDesc::NoDepth()
        );

        pointLightsSrv = device->getRegistry()->allocate();
        terrain=std::make_shared<MaterialPass>(device,globalRS,pManager);
    }

    bool LightingPass::isEnabled(const RenderContext& ctx) const {
        return !isGBufferDebugMode(ctx.viewMode);
    }

    void LightingPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        terrain->schedule(graph,ctx);
        struct LightGraphData {
            rgResourceHandle albedo;
            rgResourceHandle normal;
            rgResourceHandle emissive;
            rgResourceHandle worldPos;
            rgResourceHandle velocity;
            rgResourceHandle finalColor;
        };

        graph.addPass<LightGraphData>("Lighting_Pass",
            [&](rgBuilder& builder, LightGraphData& data) {
                data.albedo = builder.getTexture("GBuffer_Albedo");
                data.normal = builder.getTexture("GBuffer_Normal");
                data.emissive = builder.getTexture("GBuffer_Emissive");
                data.worldPos = builder.getTexture("GBuffer_WorldPos");
                data.velocity = builder.getTexture("GBuffer_Velocity");

                textureDesc finalDesc = textureDesc::renderTarget(ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R16G16B16A16_FLOAT, 0,0,0,1);
                data.finalColor = builder.createTexture("SceneColor", finalDesc);

                builder.read(data.albedo);
                builder.read(data.normal);
                builder.read(data.emissive);
                builder.read(data.worldPos);
                builder.read(data.velocity);

                builder.writeRenderTarget(data.finalColor);
            },
            [this, ctx](const LightGraphData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(globalRootSignature);
                cmdList.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());

                D3D12_VIEWPORT renderVP = { 0.0f, 0.0f, (float)ctx.renderWidth, (float)ctx.renderHeight, 0.0f, 1.0f };
                D3D12_RECT renderRect = { 0, 0, (LONG)ctx.renderWidth, (LONG)ctx.renderHeight };
                cmdList.getGraphicsCommandList()->RSSetViewports(1, &renderVP);
                cmdList.getGraphicsCommandList()->RSSetScissorRects(1, &renderRect);

                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                cmdList.setPipelineState(pso.Get());

                std::vector<core::PointLightGPU> pointLights;
                auto lightView = ctx.registry->view<core::transform, core::PointLightComponent>();
                for (auto entity : lightView) {
                    auto& tf = lightView.get<core::transform>(entity);
                    auto& pl = lightView.get<core::PointLightComponent>(entity);

                    core::PointLightGPU gpuLight;
                    gpuLight.position = tf.position;
                    gpuLight.radius = pl.radius;
                    gpuLight.color = pl.color;
                    gpuLight.intensity = pl.intensity;
                    pointLights.push_back(gpuLight);
                }

                if (!pointLights.empty()) {
                    size_t dataSize = pointLights.size() * sizeof(core::PointLightGPU);

                    auto allocation = ctx.dynamicBuffers->allocate(ctx.frameIndex, dataSize, sizeof(core::PointLightGPU));

                    memcpy(allocation.cpuAddress, pointLights.data(), dataSize);

                    uint32_t firstElement = static_cast<uint32_t>(allocation.offset / sizeof(core::PointLightGPU));

                    ctx.device->getRegistry()->createSrvBuffer(
                        ctx.device->getNativeDevice(),
                        allocation.resource,
                        static_cast<uint32_t>(pointLights.size()),
                        sizeof(core::PointLightGPU),
                        pointLightsSrv,
                        firstElement
                    );
                }

                LightingData lightData = {};

                DirectX::XMVECTOR det;
                DirectX::XMMATRIX invView = DirectX::XMMatrixInverse(&det, ctx.viewMatrix);
                DirectX::XMStoreFloat4(&lightData.cameraPos, invView.r[3]);

                lighting->configure(ctx,lightData);

                lightData.albedoTexIdx = rgCtx.getSrvIndex(data.albedo);
                lightData.normalTexIdx = rgCtx.getSrvIndex(data.normal);
                lightData.emissiveAoTexIdx = rgCtx.getSrvIndex(data.emissive);
                lightData.worldPosTexIdx = rgCtx.getSrvIndex(data.worldPos);
                lightData.velocityTexIdx = rgCtx.getSrvIndex(data.velocity);
                lightData.viewMode = g_viewMode.asEnum();

                lightData.pointLightsBufferIdx = pointLightsSrv.index;
                lightData.pointLightCount = static_cast<uint32_t>(pointLights.size());

                terrain->bind(lightData,ctx.frameIndex);
                lighting->integrate(ctx,cmdList,lightData,globalRootSignature);
                cmdList.setPipelineState(pso.Get());
                ctx.bindLightingData(cmdList, lightData);
				cmdList.drawInstanced(3, 1, 0, 0);
                lighting->end(ctx,cmdList);
            }
        );
    }

    void TransparentPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;

        std::wstring path = core::getAssetFullPath(L"shaders/particles.hlsl");

        pso = pManager->getGraphicsPSO(
            "ParticlesAdditivePSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            {},
            { DXGI_FORMAT_R16G16B16A16_FLOAT },
            device->getDepthFormat(),
            rhi::RenderStateDesc::Additive()
        );
    }

    bool TransparentPass::isEnabled(const RenderContext& ctx) const {
        return !isGBufferDebugMode(ctx.viewMode);
    }

    void TransparentPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        struct TransparentData {
            rgResourceHandle sceneColor;
            rgResourceHandle depth;
        };

        graph.addPass<TransparentData>("Transparent_Pass",
            [&](rgBuilder& builder, TransparentData& data) {
                data.sceneColor = builder.getTexture("SceneColor");

                data.depth = builder.getTexture("MainDepth");

                builder.writeRenderTarget(data.sceneColor, false);

                builder.readDepthStencil(data.depth);
            },
            [this, ctx](const TransparentData& , rgExecutionContext& , d3d12CommandList& cmdList) {
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(globalRootSignature);
                cmdList.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());

                D3D12_VIEWPORT renderVP = { 0.0f, 0.0f, (float)ctx.renderWidth, (float)ctx.renderHeight, 0.0f, 1.0f };
                D3D12_RECT renderRect = { 0, 0, (LONG)ctx.renderWidth, (LONG)ctx.renderHeight };
                cmdList.getGraphicsCommandList()->RSSetViewports(1, &renderVP);
                cmdList.getGraphicsCommandList()->RSSetScissorRects(1, &renderRect);

                cmdList.setPipelineState(pso.Get());

                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

                auto view = ctx.registry->view<core::ParticleRenderComponent>();
				for (auto entity : view) {
				    auto& emitter = view.get<core::ParticleRenderComponent>(entity);

				    SceneData sceneData = {};
				    sceneData.view = DirectX::XMMatrixTranspose(ctx.viewMatrix);
				    sceneData.proj = DirectX::XMMatrixTranspose(ctx.projMatrix);

				    ctx.bindSceneData(cmdList, sceneData);

				    PushConstants constants = {};
				    constants.vbIdx = emitter.srvIndex;
				    constants.extraData = *reinterpret_cast<uint32_t*>(&emitter.particleSize);

				    cmdList.pushGraphicsConstants(constants);

				    cmdList.drawInstanced(6, emitter.maxParticles, 0, 0);
				}

		        auto cudaView = ctx.registry->view<core::CudaParticleRenderComponent>();
		        for (auto entity : cudaView) {
		            auto& emitter = cudaView.get<core::CudaParticleRenderComponent>(entity);

		            SceneData sceneData{};
		            sceneData.view = DirectX::XMMatrixTranspose(ctx.viewMatrix);
		            sceneData.proj = DirectX::XMMatrixTranspose(ctx.projMatrix);
		            ctx.bindSceneData(cmdList, sceneData);

		            PushConstants constants{};
		            constants.vbIdx     = emitter.srvIndex;
		            constants.chunkId   = 0;
		            constants.extraData = *reinterpret_cast<uint32_t*>(&emitter.particleSize);

		            cmdList.pushGraphicsConstants(constants);

		            cmdList.drawInstanced(6, emitter.maxParticles, 0, 0);
		        }
            }
        );
    }

    void TAAPass::initialize(graphicsDevice* , ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;
        std::wstring path = core::getAssetFullPath(L"shaders/taa.hlsl");
        pso = pManager->getComputePSO("TAAPSO", { path, L"CSMain", L"cs_6_2", {} });
    }

    void TAAPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        struct TAAData {
            rgResourceHandle sceneColor;
            rgResourceHandle velocity;
            rgResourceHandle historyRead;
            rgResourceHandle historyWrite;
        };

        graph.addPass<TAAData>("TAA_Pass",
            [&](rgBuilder& builder, TAAData& data) {
                const uint32_t bufferCount = ctx.device->getSettings().frameCount;
                const uint32_t previousIndex = (ctx.frameIndex + bufferCount - 1) % bufferCount;

                std::string readName  = "TAA_History_" + std::to_string(previousIndex);
                std::string writeName = "TAA_History_" + std::to_string(ctx.frameIndex);

                textureDesc desc = textureDesc::renderTarget(ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R16G16B16A16_FLOAT, 0,0,0,0);
                desc.allowUAV = true;

                data.historyRead  = builder.createPersistentTexture(readName, desc);
                data.historyWrite = builder.createPersistentTexture(writeName, desc);

                data.sceneColor = builder.getTexture("SceneColor");
                data.velocity = builder.getTexture("GBuffer_Velocity");

                builder.readCompute(data.sceneColor);
                builder.readCompute(data.velocity);
                builder.readCompute(data.historyRead);
                builder.writeCompute(data.historyWrite);
            },
            [this, ctx](const TAAData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                cmdList.setPipelineState(pso.Get());
                cmdList.setComputeRootSignature(globalRootSignature);
                cmdList.bindComputeBindlessHeaps(ctx.device->getRegistry()->getHeap());

                struct TAAParams {
                    uint32_t colorIdx;
                    uint32_t velocityIdx;
                    uint32_t historyIdx;
                    uint32_t outputIdx;
                } params;

                params.colorIdx    = rgCtx.getSrvIndex(data.sceneColor);
                params.velocityIdx = rgCtx.getSrvIndex(data.velocity);
                params.historyIdx  = rgCtx.getSrvIndex(data.historyRead);
                params.outputIdx   = rgCtx.getUavIndex(data.historyWrite);

                cmdList.getGraphicsCommandList()->SetComputeRoot32BitConstants(0, sizeof(TAAParams) / 4, &params, 0);

                UINT groupsX = (ctx.renderWidth + 7) / 8;
                UINT groupsY = (ctx.renderHeight + 7) / 8;
                cmdList.dispatch(groupsX, groupsY, 1);
            }
        );
    }

    bool TAAPass::isEnabled(const RenderContext& ctx) const {
        return taaRunsThisFrame(ctx);
    }

    void OutputPass::initialize(graphicsDevice* , ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;
        std::wstring path = core::getAssetFullPath(L"shaders/postprocess.hlsl");

        pso = pManager->getGraphicsPSO("TonemapPSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            {},
            { DXGI_FORMAT_R8G8B8A8_UNORM },
            DXGI_FORMAT_UNKNOWN,
            rhi::RenderStateDesc::NoDepth()
        );
    }

    void OutputPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        struct TonemapData { rgResourceHandle srcHDR, dstLDR; };

        graph.addPass<TonemapData>("Tonemap_Pass",
            [&](rgBuilder& builder, TonemapData& data) {
                std::string srcName = taaRunsThisFrame(ctx) ?
                    "TAA_History_" + std::to_string(ctx.frameIndex) :
                    "SceneColor";

                data.srcHDR = builder.getTexture(srcName);

                data.dstLDR = builder.importResource("BackBuffer", ctx.currentBackBuffer,
                                                     ctx.currentBackBuffer->getState());

                builder.read(data.srcHDR);
                builder.writeRenderTarget(data.dstLDR);
            },
            [this, ctx](const TonemapData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(globalRootSignature);
                cmdList.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());

                D3D12_VIEWPORT displayVP = { 0.0f, 0.0f, (float)ctx.displayWidth, (float)ctx.displayHeight, 0.0f, 1.0f };
                D3D12_RECT displayRect = { 0, 0, (LONG)ctx.displayWidth, (LONG)ctx.displayHeight };
                cmdList.getGraphicsCommandList()->RSSetViewports(1, &displayVP);
                cmdList.getGraphicsCommandList()->RSSetScissorRects(1, &displayRect);

                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                cmdList.setPipelineState(pso.Get());

                PushConstants constants = {};
                constants.vbIdx = rgCtx.getSrvIndex(data.srcHDR);
                float gain = std::exp2(gLightingSettings.exposure);
                std::memcpy(&constants.chunkId,&gain,sizeof(gain));
                constants.materialId = gLightingSettings.toneMap;
                cmdList.pushGraphicsConstants(constants);

                cmdList.drawInstanced(3, 1, 0, 0);
            }
        );

        if (outputTarget == OutputTarget::Offscreen) {
            struct HandoffData { rgResourceHandle target; };
            graph.addPass<HandoffData>("Output_Handoff",
                [&](rgBuilder& builder, HandoffData& data) {
                    data.target = builder.getTexture("BackBuffer");
                    builder.setShaderResourceState(data.target);
                },
                [](const HandoffData&, rgExecutionContext&, d3d12CommandList&) {}
            );
            return;
        }

        struct UIData { rgResourceHandle target; };
        graph.addPass<UIData>("UI_Pass",
            [&](rgBuilder& builder, UIData& data) {
                data.target = builder.getTexture("BackBuffer");
                builder.writeRenderTarget(data.target, false);
            },
            [=](const UIData& , rgExecutionContext& , d3d12CommandList& cmdList) {
                D3D12_CPU_DESCRIPTOR_HANDLE rtv = ctx.currentRtv;
                cmdList.getGraphicsCommandList()->OMSetRenderTargets(1, &rtv, FALSE, nullptr);

                ImGui::Render();
                ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), cmdList.getGraphicsCommandList());
            }
        );

        struct PresentData { rgResourceHandle target; };
        graph.addPass<PresentData>("Present_Pass",
            [&](rgBuilder& builder, PresentData& data) {
                data.target = builder.getTexture("BackBuffer");
                builder.setPresentState(data.target);
            },
            [](const PresentData&, rgExecutionContext&, d3d12CommandList&) {}
        );
    }
}
