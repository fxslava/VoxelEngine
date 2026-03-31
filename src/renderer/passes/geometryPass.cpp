#include "renderer/passes/geometryPass.h"
#include "renderer/mesh/staticMesh.h"
#include "core/transform.h"
#include <vector>

namespace renderer {

    void GeometryPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, shaderCache* shaders) {
        rootSignature = globalRS;

        std::wstring shaderPath = core::getAssetFullPath(L"shaders/shaders.hlsl"); 
        
        IDxcBlob* vsIABlob = shaders->getOrCompile("BaseVS_IA", shaderPath, L"VSMain_IA", L"vs_6_2");
        IDxcBlob* vsBindlessBlob = shaders->getOrCompile("BaseVS_Bindless", shaderPath, L"VSMain_Bindless", L"vs_6_2");
        IDxcBlob* psBlob = shaders->getOrCompile("BasePS", shaderPath, L"PSMain", L"ps_6_2");

        std::vector<D3D12_INPUT_ELEMENT_DESC> inputElementDescs = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 0,  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 36, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }
        };

        std::vector<DXGI_FORMAT> rtvFormats = { DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM }; // Albedo, Normal
        
        // 1. Classic IA PSO
        classicPSO = graphicsPsoBuilder()
            .setRootSignature(globalRS)
            .setVertexShader(vsIABlob)
            .setPixelShader(psBlob)
            .setInputLayout(inputElementDescs) 
            .setRenderTargetFormats(rtvFormats)
            .setDepthStencilFormat(device->getDepthFormat())
            .setTopologyType(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE)
            .build(device->getNativeDevice()); 

        // 2. Bindless PSO
        bindlessPSO = graphicsPsoBuilder()
            .setRootSignature(globalRS)
            .setVertexShader(vsBindlessBlob)
            .setPixelShader(psBlob)
            .setInputLayout({})
            .setRenderTargetFormats(rtvFormats)
            .setDepthStencilFormat(device->getDepthFormat())
            .setTopologyType(D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE)
            .build(device->getNativeDevice());
    }

    void GeometryPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        struct GeomData { rgResourceHandle albedo; rgResourceHandle normal; rgResourceHandle tessellatedVerts; };
        
        graph.addPass<GeomData>("Geometry_Pass",
            [&](rgBuilder& builder, GeomData& data) {
                textureDesc albedoDesc = textureDesc::renderTarget(ctx.screenWidth, ctx.screenHeight, DXGI_FORMAT_R8G8B8A8_UNORM, 0.1f, 0.1f, 0.1f, 1.0f);
                textureDesc normalDesc = textureDesc::renderTarget(ctx.screenWidth, ctx.screenHeight, DXGI_FORMAT_R8G8B8A8_UNORM, 0.0f, 0.0f, 0.0f, 1.0f);

                data.albedo = builder.createTexture("GBuffer_Albedo", albedoDesc);
                data.normal = builder.createTexture("GBuffer_Normal", normalDesc);
                
                builder.writeRenderTarget(data.albedo);
                builder.writeRenderTarget(data.normal);
                
                data.tessellatedVerts = builder.getBuffer("TessellatedCube");
                builder.readCompute(data.tessellatedVerts); 
            },
            [this, ctx](const GeomData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(rootSignature);

                auto globalHeapStart = ctx.device->getRegistry()->getHeap()->GetGPUDescriptorHandleForHeapStart();
                cmdList.setGraphicsRootDescriptorTable(2, globalHeapStart);
                cmdList.setGraphicsRootDescriptorTable(3, globalHeapStart);
                cmdList.setGraphicsRootDescriptorTable(4, globalHeapStart);
                cmdList.setGraphicsRootDescriptorTable(5, globalHeapStart);

                D3D12_CPU_DESCRIPTOR_HANDLE rtvAlbedo = rgCtx.getRtv(data.albedo);
                D3D12_CPU_DESCRIPTOR_HANDLE rtvNormal = rgCtx.getRtv(data.normal);
                D3D12_CPU_DESCRIPTOR_HANDLE nativeRTVs[] = { rtvAlbedo, rtvNormal };
                descriptorHandle dsvHandle = ctx.device->getDsvHandle();
                
                cmdList.getGraphicsCommandList()->OMSetRenderTargets(2, nativeRTVs, FALSE, &dsvHandle.cpuHandle);

                const float clearColor[] = { 0.1f, 0.1f, 0.1f, 1.0f };
                const float clearNormal[] = { 0.0f, 0.0f, 0.0f, 1.0f };
                cmdList.getGraphicsCommandList()->ClearRenderTargetView(rtvAlbedo, clearColor, 0, nullptr);
                cmdList.getGraphicsCommandList()->ClearRenderTargetView(rtvNormal, clearNormal, 0, nullptr);
                cmdList.clearDepthStencil(dsvHandle, 1.0f, 0);

                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

                auto view = ctx.registry->view<core::transform, core::MeshComponent, core::MaterialComponent>();
                
                struct RootConstants {
                    uint32_t vbIdx; uint32_t texIdx; uint32_t chunkId; uint32_t materialId;
                } constants;

                // --- CLASSIC IA ---
                cmdList.setPipelineState(classicPSO.Get());
                for (auto entity : view) {
                    auto& mesh = view.get<core::MeshComponent>(entity);
                    if (mesh.pipeline != core::RenderPipeline::ClassicIA) continue;

                    auto& tf = view.get<core::transform>(entity);
                    auto& mat = view.get<core::MaterialComponent>(entity);

                    struct SceneData { DirectX::XMMATRIX model, view, proj, mvp; } sceneData;
                    sceneData.model = DirectX::XMMatrixTranspose(tf.getMatrix());
                    sceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                    sceneData.proj  = DirectX::XMMatrixTranspose(ctx.projMatrix);
                    sceneData.mvp   = DirectX::XMMatrixTranspose(tf.getMatrix() * ctx.viewMatrix * ctx.projMatrix);

                    dynamicAllocation cbvAlloc = ctx.dynamicBuffers->allocate(ctx.frameIndex, sizeof(SceneData));
                    memcpy(cbvAlloc.cpuAddress, &sceneData, sizeof(SceneData));
                    cmdList.setGraphicsRootConstantBufferView(1, cbvAlloc.gpuAddress);

                    constants.vbIdx = 0; 
                    constants.texIdx = mat.textureIndex;
                    constants.chunkId = 0; constants.materialId = 0;
                    cmdList.setGraphicsRoot32BitConstants(0, 4, &constants, 0);

                    ((cubeMesh*)mesh.meshPtr)->draw(&cmdList);
                }

                // --- BINDLESS TESSELLATION ---
                cmdList.setPipelineState(bindlessPSO.Get());
                for (auto entity : view) {
                    auto& mesh = view.get<core::MeshComponent>(entity);
                    if (mesh.pipeline != core::RenderPipeline::BindlessTessellation) continue;

                    auto& tf = view.get<core::transform>(entity);
                    auto& mat = view.get<core::MaterialComponent>(entity);

                    struct SceneData { DirectX::XMMATRIX model, view, proj, mvp; } sceneData;
                    sceneData.model = DirectX::XMMatrixTranspose(tf.getMatrix());
                    sceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                    sceneData.proj  = DirectX::XMMatrixTranspose(ctx.projMatrix);
                    sceneData.mvp   = DirectX::XMMatrixTranspose(tf.getMatrix() * ctx.viewMatrix * ctx.projMatrix);

                    dynamicAllocation cbvAlloc = ctx.dynamicBuffers->allocate(ctx.frameIndex, sizeof(SceneData));
                    memcpy(cbvAlloc.cpuAddress, &sceneData, sizeof(SceneData));
                    cmdList.setGraphicsRootConstantBufferView(1, cbvAlloc.gpuAddress);

                    constants.vbIdx = rgCtx.getSrv(data.tessellatedVerts).index;
                    constants.texIdx = mat.textureIndex;
                    constants.chunkId = 0; constants.materialId = 0;
                    cmdList.setGraphicsRoot32BitConstants(0, 4, &constants, 0);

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