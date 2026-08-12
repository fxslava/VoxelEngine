#include "renderer/passes/geometryPass.h"
#include "renderer/vertex.h"
#include "assets/materialLibrary.h"
#include "core/renderContracts.h"
#include "scene/sceneComponents.h"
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

        // === WIREFRAME VARIANTS ===
        //
        // Identical in every respect but the rasteriser state -- same shaders,
        // same input layout, same G-buffer formats -- so the wireframe is
        // written into the G-buffer exactly as the solid geometry would be and
        // the deferred resolve downstream needs to know nothing about it. That
        // is what makes the wireframe come out lit rather than as flat lines.
        //
        // The names are what key the PSO cache, so they have to differ from the
        // solid pair above or the cache would hand back the solid pipeline.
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

                // Imported at the state the resource says it is in, not at a
                // hardcoded DEPTH_WRITE. The depth buffer does not always end a
                // frame writable any more: DebugViewPass samples it for the
                // Depth view mode, which leaves it in PIXEL_SHADER_RESOURCE. An
                // import that insisted on DEPTH_WRITE would record no barrier
                // the next frame -- the graph would believe it was already
                // there -- and the DSV would be bound over a resource still in
                // the read state. Same reasoning as the back buffer's import in
                // OutputPass.
                data.depth = builder.importResource("MainDepth", ctx.device->getDepthTexture(),
                                                    ctx.device->getDepthTexture()->getState());
                builder.writeDepthStencil(data.depth, true);
                
                data.tessellatedVerts = builder.getBuffer("TessellatedCube");
                builder.readCompute(data.tessellatedVerts); 
            },
            [this, ctx](const GeomData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(rootSignature);

                D3D12_VIEWPORT renderVP = { 0.0f, 0.0f, (float)ctx.renderWidth, (float)ctx.renderHeight, 0.0f, 1.0f };
                D3D12_RECT renderRect = { 0, 0, (LONG)ctx.renderWidth, (LONG)ctx.renderHeight };
                cmdList.getGraphicsCommandList()->RSSetViewports(1, &renderVP);
                cmdList.getGraphicsCommandList()->RSSetScissorRects(1, &renderRect);

                // [NEW] One call instead of four magic tables!
                cmdList.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());

                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

                // No MaterialComponent in the view any more: an entity may now
                // describe its surface either way, and requiring the reflected
                // component would exclude every entity authored in the editor.
                // Which one an entity has is decided per draw, below.
                auto view = ctx.registry->view<core::transform, core::MeshComponent>();

                // Binds b2 and reports whether the entity described a surface at
                // all. The authored material wins where both are present: it is
                // the one a .scene file can name, and an entity that carries it
                // was authored against it.
                //
                // False means "draw nothing", which is what the old
                // <..., MaterialComponent> view did implicitly. Drawing anyway
                // would sample whatever the previous entity left bound at b2.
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
                    jitter = core::getJitter(ctx.absoluteFrameCount, ctx.renderWidth, ctx.renderHeight);
                }
                
                DirectX::XMMATRIX jitteredProj = ctx.projMatrix;
                jitteredProj.r[2].m128_f32[0] += jitter.x; 
                jitteredProj.r[2].m128_f32[1] += jitter.y;

                // Which of the two rasteriser states this frame draws with. The
                // choice is per frame, not per draw: every G-buffer pass reads
                // the same ctx.viewMode, so the wireframe is all-or-nothing
                // across the scene the way a view mode should be.
                const bool wireframe = isWireframeMode(ctx.viewMode);

                // --- CLASSIC IA ---
                cmdList.setPipelineState(wireframe ? classicWireframePSO.Get() : classicPSO.Get());
                for (auto entity : view) {
                    auto& mesh = view.get<core::MeshComponent>(entity);
                    if (mesh.pipeline != core::RenderPipeline::ClassicIA) continue;

                    auto& tf = view.get<core::transform>(entity);

                    // 1. Build the system data (a clean C++ struct)
                    SceneData sceneData;
                    sceneData.model = DirectX::XMMatrixTranspose(tf.currentMatrix);
                    sceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                    sceneData.proj  = DirectX::XMMatrixTranspose(jitteredProj);
                    sceneData.mvp   = DirectX::XMMatrixTranspose(tf.currentMatrix * ctx.viewMatrix * jitteredProj);

                    // [NEW] Compute the previous frame's matrix (WITHOUT the previous frame's jitter, for stability!)
                    sceneData.prevMvp = DirectX::XMMatrixTranspose(tf.previousMatrix * ctx.prevViewMatrix * ctx.prevProjMatrix);
                    sceneData.jitter  = jitter;

                    // [MAGIC HERE] Delegate all the low-level dirt to the context!
                    ctx.bindSceneData(cmdList, sceneData);
                    if (!bindEntityMaterial(cmdList, entity)) continue;

                    // 2. Submit the push constants
                    PushConstants constants = {};
                    constants.vbIdx = 0;
                    cmdList.pushGraphicsConstants(constants);

                    // 3. Draw
                    cmdList.getGraphicsCommandList()->IASetVertexBuffers(0, 1, &mesh.vbView);
                    cmdList.getGraphicsCommandList()->IASetIndexBuffer(&mesh.ibView);
                    cmdList.getGraphicsCommandList()->DrawIndexedInstanced(mesh.indexCount, 1, 0, 0, 0);
                }

                // --- BINDLESS TESSELLATION ---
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

                    // [NEW] Compute the previous frame's matrix (WITHOUT the previous frame's jitter, for stability!)
                    sceneData.prevMvp = DirectX::XMMatrixTranspose(tf.previousMatrix * ctx.prevViewMatrix * ctx.prevProjMatrix);
                    sceneData.jitter  = jitter;

                    // [MAGIC AGAIN]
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