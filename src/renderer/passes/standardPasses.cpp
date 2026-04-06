#include "renderer/passes/standardPasses.h"
#include "core/debugVariable.h"
#include "renderer/vertex.h"
#include "renderer/renderContracts.h"
#include <imgui.h>
#include "imgui_impl_dx12.h"
#include "core/dxHelper.h"
#include "rhi/pipeline/shaderReflector.h"
#include <scene/transform.h>

#pragma optimize("", off)

static core::DebugVariable g_viewMode("r_viewMode", 
    core::EnumData{ 0, { "Albedo", "Normals", "Emissive / AO", "Depth (WIP)", "Final Lighting", "Velocity" } }, 
    "Select render target to display"
);

core::DebugVariable g_taaEnabled("r_taa", true, "Enable Temporal Anti-Aliasing");

namespace renderer {

    // === COMPUTE TESSELLATION ===
    void ComputeTessellationPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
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
                
                // Это автоматически забиндит слоты 3, 4, 5, 6!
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

        // Пасс освещения не читает и не пишет в буфер глубины!
        pso = pManager->getGraphicsPSO("LightingPSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            {}, 
            { DXGI_FORMAT_R16G16B16A16_FLOAT }, 
            DXGI_FORMAT_UNKNOWN,
            rhi::RenderStateDesc::NoDepth() // <--- [NEW] Исправляет Warning!
        );

        pointLightsSrv = device->getRegistry()->allocate();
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
                // Забираем G-Buffer
                data.albedo = builder.getTexture("GBuffer_Albedo");
                data.normal = builder.getTexture("GBuffer_Normal");
                data.emissive = builder.getTexture("GBuffer_Emissive");
                data.worldPos = builder.getTexture("GBuffer_WorldPos");
                data.velocity = builder.getTexture("GBuffer_Velocity");

                // Создаем текстуру для финальной картинки (HDR 16-bit)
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

                // === 1. СОБИРАЕМ ТОЧЕЧНЫЕ ИСТОЧНИКИ СВЕТА ИЗ ECS ===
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

                // === 2. ЗАЛИВАЕМ В DYNAMIC BUFFER (Upload Heap) ===
                if (!pointLights.empty()) {
                    size_t dataSize = pointLights.size() * sizeof(core::PointLightGPU);
                    
                    // 1. Берем кусок памяти на этот кадр (с выравниванием под элементы)
                    auto allocation = ctx.dynamicBuffers->allocate(ctx.frameIndex, dataSize, sizeof(core::PointLightGPU));
                    
                    // 2. Копируем данные
                    memcpy(allocation.cpuAddress, pointLights.data(), dataSize);
                    
                    // 3. Элегантно обновляем SRV-дескриптор, используя новые поля!
                    uint32_t firstElement = static_cast<uint32_t>(allocation.offset / sizeof(core::PointLightGPU));
                    
                    ctx.device->getRegistry()->createSrvBuffer(
                        ctx.device->getNativeDevice(),
                        allocation.resource,        // Передаем ID3D12Resource
                        pointLights.size(),         // Количество ламп
                        sizeof(core::PointLightGPU),// Stride
                        pointLightsSrv,             // Наш постоянный индекс
                        firstElement                // Смещение (в штуках)
                    );
                }

                // === 3. НАСТРАИВАЕМ ПАРАМЕТРЫ СВЕТА (LightingData) ===
                LightingData lightData = {};
                
                // Достаем позицию камеры из матрицы вида
                DirectX::XMVECTOR det;
                DirectX::XMMATRIX invView = DirectX::XMMatrixInverse(&det, ctx.viewMatrix);
                DirectX::XMStoreFloat4(&lightData.cameraPos, invView.r[3]);
                
                // Настройки Directional Light (Солнца)
                lightData.lightDir = { 1.0f, 1.0f, -1.0f, 5.0f }; 
                lightData.lightColor = { 1.0f, 0.95f, 0.9f, 1.0f };

                // Индексы G-Buffer
                lightData.albedoTexIdx = rgCtx.getSrvIndex(data.albedo);
                lightData.normalTexIdx = rgCtx.getSrvIndex(data.normal);
                lightData.emissiveAoTexIdx = rgCtx.getSrvIndex(data.emissive);
                lightData.worldPosTexIdx = rgCtx.getSrvIndex(data.worldPos);
                lightData.velocityTexIdx = rgCtx.getSrvIndex(data.velocity);
                lightData.viewMode = g_viewMode.asEnum();

                // [NEW] Данные массива Point Lights
                lightData.pointLightsBufferIdx = pointLightsSrv.index;
                lightData.pointLightCount = static_cast<uint32_t>(pointLights.size());

                // Биндим и рисуем полноэкранный треугольник!
                ctx.bindSceneData(cmdList, lightData); 
                cmdList.drawInstanced(3, 1, 0, 0); 
            }
        );
    }

    // === TRANSPARENT PASS (PARTICLES) ===
    void TransparentPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;
        
        std::wstring path = core::getAssetFullPath(L"shaders/particles.hlsl");

        // Создаем PSO для частиц
        pso = pManager->getGraphicsPSO(
            "ParticlesAdditivePSO",
            { path, L"VSMain", L"vs_6_2", {} },
            { path, L"PSMain", L"ps_6_2", {} },
            {}, // Пустой Input Layout, так как используем Vertex Pulling из SV_VertexID
            { DXGI_FORMAT_R16G16B16A16_FLOAT }, // Рисуем в HDR-буфер SceneColor
            device->getDepthFormat(),           // Формат Z-буфера
            rhi::RenderStateDesc::Additive()    // [NEW] Наш элегантный аддитивный пресет!
        );
    }

    void TransparentPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        struct TransparentData {
            rgResourceHandle sceneColor;
            rgResourceHandle depth;
        };

        graph.addPass<TransparentData>("Transparent_Pass",
            [&](rgBuilder& builder, TransparentData& data) {
                // 1. Берем HDR-текстуру, в которую только что отработал LightingPass
                data.sceneColor = builder.getTexture("SceneColor");
                
                // 2. Берем главный Z-буфер для Depth-Test (чтобы частицы прятались за стенами)
                data.depth = builder.getTexture("MainDepth");

                // ВАЖНО: false означает "не очищать (LoadOp::Load)", мы пишем ПОВЕРХ существующей картинки
                builder.writeRenderTarget(data.sceneColor, false);
                
                // ВАЖНО: Читаем Depth, так как в стейте Additive отключена запись (DepthWriteMask = ZERO)
                builder.readDepthStencil(data.depth); 
            },
            [this, ctx](const TransparentData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(globalRootSignature);
                cmdList.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());

                D3D12_VIEWPORT renderVP = { 0.0f, 0.0f, (float)ctx.renderWidth, (float)ctx.renderHeight, 0.0f, 1.0f };
                D3D12_RECT renderRect = { 0, 0, (LONG)ctx.renderWidth, (LONG)ctx.renderHeight };
                cmdList.getGraphicsCommandList()->RSSetViewports(1, &renderVP);
                cmdList.getGraphicsCommandList()->RSSetScissorRects(1, &renderRect);
                
                cmdList.setPipelineState(pso.Get());
                
                // Биллборды будем рисовать обычными треугольниками (2 треугольника = 1 частица)
                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

                auto view = ctx.registry->view<core::ParticleRenderComponent>();
				for (auto entity : view) {
				    auto& emitter = view.get<core::ParticleRenderComponent>(entity);
				    
				    // Биндим матрицы для конкретной системы (если она привязана к transform, 
				    // хотя пока они в мировых координатах)
				    SceneData sceneData = {}; 
				    sceneData.view = DirectX::XMMatrixTranspose(ctx.viewMatrix);
				    sceneData.proj = DirectX::XMMatrixTranspose(ctx.projMatrix);
				    //sceneData.viewProj = DirectX::XMMatrixTranspose(ctx.viewMatrix * ctx.projMatrix);
				    ctx.bindSceneData(cmdList, sceneData);

				    PushConstants constants = {};
				    constants.vbIdx = emitter.srvIndex; // У каждой системы свой личный индекс!
				    constants.extraData = *reinterpret_cast<uint32_t*>(&emitter.particleSize); 

				    cmdList.pushGraphicsConstants(constants);

				    // Рисуем все слоты (мертвые отсекутся в вершинном шейдере)
				    cmdList.drawInstanced(6, emitter.maxParticles, 0, 0);
				}

                // [NEW] Отрисовка CUDA-driven частиц
		        auto cudaView = ctx.registry->view<core::CudaParticleRenderComponent>();
		        for (auto entity : cudaView) {
		            auto& emitter = cudaView.get<core::CudaParticleRenderComponent>(entity);

		            // Биндим матрицы
		            SceneData sceneData{};
		            sceneData.view = DirectX::XMMatrixTranspose(ctx.viewMatrix);
		            sceneData.proj = DirectX::XMMatrixTranspose(ctx.projMatrix);
		            ctx.bindSceneData(cmdList, sceneData);

		            // Передаем Bindless-индекс Shared-буфера и размер частицы
		            PushConstants constants{};
		            constants.vbIdx     = emitter.srvIndex;
		            constants.chunkId   = 0; // Для CUDA-буферов смещение всегда 0, так как у каждой системы свой буфер
		            constants.extraData = *reinterpret_cast<uint32_t*>(&emitter.particleSize);
		            
		            cmdList.pushGraphicsConstants(constants);

		            // Рисуем! Мертвые частицы отбросятся вершинным шейдером
		            cmdList.drawInstanced(6, emitter.maxParticles, 0, 0);
		        }
            }
        );
    }

    // === TAA PASS ===
    void TAAPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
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
                std::string readName  = "TAA_History_" + std::to_string(1 - ctx.frameIndex);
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

                // Используем Push Constants для передачи индексов в шейдер
                cmdList.getGraphicsCommandList()->SetComputeRoot32BitConstants(0, sizeof(TAAParams) / 4, &params, 0);

                // Dispatch: делим экран на группы 8x8 пикселей
                UINT groupsX = (ctx.renderWidth + 7) / 8;
                UINT groupsY = (ctx.renderHeight + 7) / 8;
                cmdList.dispatch(groupsX, groupsY, 1);
            }
        );
    }

    bool TAAPass::isEnabled() const {
        return g_taaEnabled.asBool();
    }

    // === OUTPUT PASS (TONEMAP + UI + PRESENT) ===
    void OutputPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;
        std::wstring path = core::getAssetFullPath(L"shaders/postprocess.hlsl");

        // Пишем напрямую в BackBuffer (UNORM)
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
                // Если TAA включен — читаем его историю. Иначе — сырой свет.
                std::string srcName = g_taaEnabled.asBool() ? 
                    "TAA_History_" + std::to_string(ctx.frameIndex) : 
                    "SceneColor";

                data.srcHDR = builder.getTexture(srcName);
                // Импортируем BackBuffer как Render Target
                data.dstLDR = builder.importResource("BackBuffer", ctx.currentBackBuffer, D3D12_RESOURCE_STATE_PRESENT);
                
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

                // Рисуем 1 треугольник (3 вершины) на весь экран
                cmdList.drawInstanced(3, 1, 0, 0);
            }
        );

        struct UIData { rgResourceHandle target; };
        graph.addPass<UIData>("UI_Pass",
            [&](rgBuilder& builder, UIData& data) {
                data.target = builder.getTexture("BackBuffer");
                builder.writeRenderTarget(data.target, false);
            },
            [=](const UIData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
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