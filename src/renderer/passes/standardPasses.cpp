#include "renderer/passes/standardPasses.h"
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

    // The single place that decides whether TAA contributes to this frame.
    //
    // TAAPass::isEnabled() and the tonemap's choice of source texture have to
    // agree exactly: the tonemap reads "TAA_History_<frame>" when TAA ran and
    // "SceneColor" when it did not, and if the two predicates ever disagree it
    // reads a history texture that nothing wrote this frame.
    static bool taaRunsThisFrame(const RenderContext& ctx) {
        return g_taaEnabled.asBool() && !isGBufferDebugMode(ctx.viewMode);
    }

    // === COMPUTE TESSELLATION ===
    void ComputeTessellationPass::initialize(graphicsDevice* /*device*/, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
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
                
                // This automatically binds slots 3, 4, 5, 6!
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

    // === LIGHTING PASS ===
    void LightingPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;
        std::wstring path = core::getAssetFullPath(L"shaders/lighting.hlsl");

        // The lighting pass neither reads nor writes the depth buffer!
        pso = pManager->getGraphicsPSO("LightingPSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            {}, 
            { DXGI_FORMAT_R16G16B16A16_FLOAT }, 
            DXGI_FORMAT_UNKNOWN,
            rhi::RenderStateDesc::NoDepth() // <--- [NEW] Fixes the warning!
        );

        pointLightsSrv = device->getRegistry()->allocate();
    }

    bool LightingPass::isEnabled(const RenderContext& ctx) const {
        return !isGBufferDebugMode(ctx.viewMode);
    }

    void LightingPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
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
                // Grab the G-Buffer
                data.albedo = builder.getTexture("GBuffer_Albedo");
                data.normal = builder.getTexture("GBuffer_Normal");
                data.emissive = builder.getTexture("GBuffer_Emissive");
                data.worldPos = builder.getTexture("GBuffer_WorldPos");
                data.velocity = builder.getTexture("GBuffer_Velocity");

                // Create the texture for the final image (HDR 16-bit)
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

                // === 1. COLLECT POINT LIGHTS FROM THE ECS ===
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

                // === 2. POUR THEM INTO THE DYNAMIC BUFFER (Upload Heap) ===
                if (!pointLights.empty()) {
                    size_t dataSize = pointLights.size() * sizeof(core::PointLightGPU);
                    
                    // 1. Take a chunk of memory for this frame (aligned per element)
                    auto allocation = ctx.dynamicBuffers->allocate(ctx.frameIndex, dataSize, sizeof(core::PointLightGPU));
                    
                    // 2. Copy the data
                    memcpy(allocation.cpuAddress, pointLights.data(), dataSize);
                    
                    // 3. Elegantly update the SRV descriptor using the new fields!
                    uint32_t firstElement = static_cast<uint32_t>(allocation.offset / sizeof(core::PointLightGPU));
                    
                    ctx.device->getRegistry()->createSrvBuffer(
                        ctx.device->getNativeDevice(),
                        allocation.resource,        // Pass the ID3D12Resource
                        static_cast<uint32_t>(pointLights.size()), // Light count
                        sizeof(core::PointLightGPU),// Stride
                        pointLightsSrv,             // Our persistent index
                        firstElement                // Offset (in elements)
                    );
                }

                // === 3. CONFIGURE THE LIGHT PARAMETERS (LightingData) ===
                LightingData lightData = {};
                
                // Extract the camera position from the view matrix
                DirectX::XMVECTOR det;
                DirectX::XMMATRIX invView = DirectX::XMMatrixInverse(&det, ctx.viewMatrix);
                DirectX::XMStoreFloat4(&lightData.cameraPos, invView.r[3]);
                
                // Directional light (sun) settings
                lightData.lightDir = { 1.0f, 1.0f, -1.0f, 5.0f }; 
                lightData.lightColor = { 1.0f, 0.95f, 0.9f, 1.0f };

                // G-Buffer indices
                lightData.albedoTexIdx = rgCtx.getSrvIndex(data.albedo);
                lightData.normalTexIdx = rgCtx.getSrvIndex(data.normal);
                lightData.emissiveAoTexIdx = rgCtx.getSrvIndex(data.emissive);
                lightData.worldPosTexIdx = rgCtx.getSrvIndex(data.worldPos);
                lightData.velocityTexIdx = rgCtx.getSrvIndex(data.velocity);
                lightData.viewMode = g_viewMode.asEnum();

                // [NEW] Point light array data
                lightData.pointLightsBufferIdx = pointLightsSrv.index;
                lightData.pointLightCount = static_cast<uint32_t>(pointLights.size());

                // Bind and draw the fullscreen triangle!
                ctx.bindLightingData(cmdList, lightData);
				cmdList.drawInstanced(3, 1, 0, 0);
            }
        );
    }

    // === TRANSPARENT PASS (PARTICLES) ===
    void TransparentPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;
        
        std::wstring path = core::getAssetFullPath(L"shaders/particles.hlsl");

        // Create the PSO for particles
        pso = pManager->getGraphicsPSO(
            "ParticlesAdditivePSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            {}, // Empty Input Layout since we use vertex pulling from SV_VertexID
            { DXGI_FORMAT_R16G16B16A16_FLOAT }, // Draw into the HDR SceneColor buffer
            device->getDepthFormat(),           // Z-buffer format
            rhi::RenderStateDesc::Additive()    // [NEW] Our elegant additive preset!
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
                // 1. Take the HDR texture that LightingPass just finished writing
                data.sceneColor = builder.getTexture("SceneColor");
                
                // 2. Take the main Z-buffer for the depth test (so particles hide behind walls)
                data.depth = builder.getTexture("MainDepth");

                // IMPORTANT: false means "don't clear (LoadOp::Load)"; we draw ON TOP of the existing image
                builder.writeRenderTarget(data.sceneColor, false);
                
                // IMPORTANT: read Depth, since the Additive state disables writes (DepthWriteMask = ZERO)
                builder.readDepthStencil(data.depth); 
            },
            [this, ctx](const TransparentData& /*data*/, rgExecutionContext& /*rgCtx*/, d3d12CommandList& cmdList) {
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(globalRootSignature);
                cmdList.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());

                D3D12_VIEWPORT renderVP = { 0.0f, 0.0f, (float)ctx.renderWidth, (float)ctx.renderHeight, 0.0f, 1.0f };
                D3D12_RECT renderRect = { 0, 0, (LONG)ctx.renderWidth, (LONG)ctx.renderHeight };
                cmdList.getGraphicsCommandList()->RSSetViewports(1, &renderVP);
                cmdList.getGraphicsCommandList()->RSSetScissorRects(1, &renderRect);
                
                cmdList.setPipelineState(pso.Get());
                
                // Billboards are drawn as regular triangles (2 triangles = 1 particle)
                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

                auto view = ctx.registry->view<core::ParticleRenderComponent>();
				for (auto entity : view) {
				    auto& emitter = view.get<core::ParticleRenderComponent>(entity);
				    
				    // Bind the matrices for the specific system (if it's attached to a transform,
				    // though for now they are in world coordinates)
				    SceneData sceneData = {}; 
				    sceneData.view = DirectX::XMMatrixTranspose(ctx.viewMatrix);
				    sceneData.proj = DirectX::XMMatrixTranspose(ctx.projMatrix);
				    //sceneData.viewProj = DirectX::XMMatrixTranspose(ctx.viewMatrix * ctx.projMatrix);
				    ctx.bindSceneData(cmdList, sceneData);

				    PushConstants constants = {};
				    constants.vbIdx = emitter.srvIndex; // Every system has its own personal index!
				    constants.extraData = *reinterpret_cast<uint32_t*>(&emitter.particleSize); 

				    cmdList.pushGraphicsConstants(constants);

				    // Draw all slots (dead ones are culled in the vertex shader)
				    cmdList.drawInstanced(6, emitter.maxParticles, 0, 0);
				}

                // [NEW] CUDA-driven particle rendering
		        auto cudaView = ctx.registry->view<core::CudaParticleRenderComponent>();
		        for (auto entity : cudaView) {
		            auto& emitter = cudaView.get<core::CudaParticleRenderComponent>(entity);

		            // Bind the matrices
		            SceneData sceneData{};
		            sceneData.view = DirectX::XMMatrixTranspose(ctx.viewMatrix);
		            sceneData.proj = DirectX::XMMatrixTranspose(ctx.projMatrix);
		            ctx.bindSceneData(cmdList, sceneData);

		            // Pass the shared buffer's bindless index and the particle size
		            PushConstants constants{};
		            constants.vbIdx     = emitter.srvIndex;
		            constants.chunkId   = 0; // For CUDA buffers the offset is always 0 since each system has its own buffer
		            constants.extraData = *reinterpret_cast<uint32_t*>(&emitter.particleSize);
		            
		            cmdList.pushGraphicsConstants(constants);

		            // Draw! Dead particles are discarded by the vertex shader
		            cmdList.drawInstanced(6, emitter.maxParticles, 0, 0);
		        }
            }
        );
    }

    // === TAA PASS ===
    void TAAPass::initialize(graphicsDevice* /*device*/, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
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
                // Ping-pong over the real swap chain buffer count. The previous
                // "1 - frameIndex" only held for frameCount == 2: with three
                // buffers and frameIndex == 2 it underflowed to 0xFFFFFFFF and
                // minted a new persistent history texture every single frame.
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

                // Use push constants to pass the indices to the shader
                cmdList.getGraphicsCommandList()->SetComputeRoot32BitConstants(0, sizeof(TAAParams) / 4, &params, 0);

                // Dispatch: split the screen into 8x8 pixel groups
                UINT groupsX = (ctx.renderWidth + 7) / 8;
                UINT groupsY = (ctx.renderHeight + 7) / 8;
                cmdList.dispatch(groupsX, groupsY, 1);
            }
        );
    }

    bool TAAPass::isEnabled(const RenderContext& ctx) const {
        return taaRunsThisFrame(ctx);
    }

    // === OUTPUT PASS (TONEMAP + UI + PRESENT) ===
    void OutputPass::initialize(graphicsDevice* /*device*/, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;
        std::wstring path = core::getAssetFullPath(L"shaders/postprocess.hlsl");

        // Write directly into the BackBuffer (UNORM)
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
        
        // 1. TONEMAPPING PASS
        graph.addPass<TonemapData>("Tonemap_Pass",
            [&](rgBuilder& builder, TonemapData& data) {
                // If TAA is enabled — read its history. Otherwise — the raw light.
                std::string srcName = taaRunsThisFrame(ctx) ?
                    "TAA_History_" + std::to_string(ctx.frameIndex) :
                    "SceneColor";

                data.srcHDR = builder.getTexture(srcName);

                // The output surface, whatever it is: the swap chain's back
                // buffer for the runtime, the Viewport's offscreen target for the
                // editor. Imported at the state the resource says it is in rather
                // than at a hardcoded PRESENT -- an offscreen target arrives here
                // in PIXEL_SHADER_RESOURCE, and a barrier claiming otherwise
                // names a StateBefore the resource was never in.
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
                cmdList.pushGraphicsConstants(constants);

                // Draw 1 triangle (3 vertices) covering the whole screen
                cmdList.drawInstanced(3, 1, 0, 0);
            }
        );

        // An offscreen consumer composes its own frame: it draws its own UI, to
        // its own swap chain, and presents it. All this graph owes it is an image
        // it can sample, so the two passes below are skipped and the target is
        // left readable instead of presentable.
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
            [=](const UIData& /*data*/, rgExecutionContext& /*rgCtx*/, d3d12CommandList& cmdList) {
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