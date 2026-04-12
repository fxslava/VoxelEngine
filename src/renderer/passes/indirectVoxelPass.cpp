#include "renderer/passes/indirectVoxelPass.h"

#include "iRenderPipeline.h"
#include "renderer/renderContracts.h"
#include "rhi/pipeline/commandSignatureBuilder.h"
#include "core/logger.h"
#include "core/debugVariable.h"

namespace renderer {

    IndirectVoxelPass::IndirectVoxelPass(compute::render::VoxelRenderManager* voxelRenderer) : iRenderPass("IndirectVoxelPass"), voxelManager(voxelRenderer) {}

    bool IndirectVoxelPass::isEnabled() const {
        // Пасс активен ТОЛЬКО если менеджер существует и данные сгенерированы
        return voxelManager != nullptr && voxelManager->isDataReady();
    }

    void IndirectVoxelPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        rootSignature = globalRS;

        // 1. Создаем PSO (без Input Layout, мы будем тянуть ShellInstance через Bindless в шейдере)
        std::wstring shaderPath = core::getAssetFullPath(L"shaders/voxel_shell.hlsl"); 
        
        shellPSO = pManager->getGraphicsPSO("VoxelShellPSO",
            { shaderPath, L"VSMain", L"vs_6_2", {} },
            { shaderPath, L"PSMain", L"ps_6_2", {} },
            {}, // Empty layout! Vertex Pulling FTW!
            { 
                DXGI_FORMAT_R8G8B8A8_UNORM,    // Albedo
                DXGI_FORMAT_R8G8B8A8_UNORM,    // Normal
                DXGI_FORMAT_R8G8B8A8_UNORM,    // Emissive+AO
                DXGI_FORMAT_R32G32B32A32_FLOAT,// WorldPos
                DXGI_FORMAT_R16G16_FLOAT       // Velocity 
            }, 
            device->getDepthFormat()
        );

        // 2. Строим Command Signature, который ожидает D3D12_DRAW_INDEXED_ARGUMENTS
        commandSignature = rhi::commandSignatureBuilder()
		    .addDrawInstanced() 
		    .build(device->getNativeDevice());

        LOG_INFO("IndirectVoxelPass initialized successfully.");
    }

    void IndirectVoxelPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        struct VoxelData {
            rgResourceHandle shellArgs;
            rgResourceHandle shellInstances;
            rgResourceHandle albedo;
            rgResourceHandle normal;
            rgResourceHandle emissive;
            rgResourceHandle worldPos;
            rgResourceHandle velocity;
            rgResourceHandle depth;
        };

        graph.addPass<VoxelData>("Render_Voxel_Shells",
            [&](rgBuilder& builder, VoxelData& data) {
                // 1. Получаем буферы от VoxelRenderManager
                rhi::gpuBuffer* shellArgsBuf = voxelManager->getDxShellArgs();
	            rhi::gpuBuffer* shellInstBuf = voxelManager->getDxShellInstances();

	            data.shellArgs = builder.importResource(
	                "ShellIndirectArgs", shellArgsBuf, shellArgsBuf->getState());
	                
	            data.shellInstances = builder.importResource(
	                "ShellInstances", shellInstBuf, shellInstBuf->getState());

                // 2. Получаем G-Buffer
                data.albedo = builder.getTexture("GBuffer_Albedo");
                data.normal = builder.getTexture("GBuffer_Normal");
                data.emissive = builder.getTexture("GBuffer_Emissive");
                data.worldPos = builder.getTexture("GBuffer_WorldPos");
                data.velocity = builder.getTexture("GBuffer_Velocity");
                data.depth = builder.getTexture("MainDepth");

                // 3. Устанавливаем зависимости
                builder.readIndirect(data.shellArgs);     // Читаем аргументы
                builder.readCompute(data.shellInstances); // Читаем сами инстансы (Bindless SRV)

                // Пишем ПОВЕРХ существующей геометрии (clear = false)
                builder.writeRenderTarget(data.albedo, false);
                builder.writeRenderTarget(data.normal, false);
                builder.writeRenderTarget(data.emissive, false);
                builder.writeRenderTarget(data.worldPos, false);
                builder.writeRenderTarget(data.velocity, false);
                builder.writeDepthStencil(data.depth); // Включаем Depth-test
            },
            [this, ctx](const VoxelData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(rootSignature);
                cmdList.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());
                
                cmdList.setPipelineState(shellPSO.Get());
                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

                // Биндим глобальные константы кадра
                // 1. Получаем Jitter для TAA (если он у тебя глобально доступен или передается в ctx)
                DirectX::XMFLOAT2 jitter = { 0.0f, 0.0f };
                if (g_taaEnabled.asBool()) {
                    jitter = core::getJitter(ctx.absoluteFrameCount, ctx.renderWidth, ctx.renderHeight);
                }
                // Если TAA включен, Jitter нужно достать (например, через core::getJitter)
                
                DirectX::XMMATRIX jitteredProj = ctx.projMatrix;
                jitteredProj.r[2].m128_f32[0] += jitter.x; 
                jitteredProj.r[2].m128_f32[1] += jitter.y;

                // 2. Матрица Model (Мировая матрица)
                // Так как CUDA отдает нам индексы вокселей (x, y, z), нам нужно превратить их 
                // в мировые координаты. Если сетка SVO уже в мировых метрах, берем Identity.
                // Иначе сюда нужно будет прокинуть скейл и смещение ландшафта!
                DirectX::XMMATRIX modelMat = DirectX::XMMatrixIdentity(); 
                
                // 3. Заполняем ВСЮ структуру
                SceneData sceneData = {};
                sceneData.model = DirectX::XMMatrixTranspose(modelMat);
                sceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                sceneData.proj  = DirectX::XMMatrixTranspose(jitteredProj);
                
                // Считаем MVP
                sceneData.mvp = DirectX::XMMatrixTranspose(modelMat * ctx.viewMatrix * jitteredProj);
                
                // Считаем прошлый MVP (для Velocity / TAA). Если воксели статичны, modelMat не меняется
                sceneData.prevMvp = DirectX::XMMatrixTranspose(modelMat * ctx.prevViewMatrix * ctx.prevProjMatrix);

                sceneData.jitter = jitter;

                // Биндим!
                ctx.bindSceneData(cmdList, sceneData);

                // Передаем Bindless-индекс массива ShellInstance через Push Constants
                PushConstants constants = {};
                constants.vbIdx = voxelManager->getShellSrvIndex();
                constants.chunkId = 0; // Смещение 0
                cmdList.pushGraphicsConstants(constants);

                // Выполняем GPU-Driven отрисовку!
                gpuResource* argBuf = rgCtx.getResource(data.shellArgs);
                
                // ВАЖНО: Мы делаем 1 вызов ExecuteIndirect. Количество инстансов (вокселей)
                // GPU сам прочитает из буфера argBuf (куда CUDA записала данные)
                cmdList.executeIndirect(
                    commandSignature.Get(), 
                    1,     
                    argBuf, 
                    0      
                );
            }
        );
    }

    void IndirectVoxelPass::destroy() {
        shellPSO.Reset();
        commandSignature.Reset();
        LOG_INFO("IndirectVoxelPass destroyed.");
    }
}