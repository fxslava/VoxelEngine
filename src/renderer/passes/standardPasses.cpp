#include "renderer/passes/standardPasses.h"
#include "core/debugVariable.h"
#include "renderer/mesh/staticMesh.h"
#include <imgui.h>
#include "imgui_impl_dx12.h"
#include "core/dxHelper.h"


static core::DebugVariable g_viewMode("r_viewMode", 
    core::EnumData{ 0, { "Albedo", "Normals", "Depth (WIP)", "Final Lighting (WIP)" } }, 
    "Select render target to display"
);

namespace renderer {

    // === COMPUTE TESSELLATION ===
    void ComputeTessellationPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, shaderCache* shaders) {
        globalRootSignature = globalRS;

        std::wstring computePath = core::getAssetFullPath(L"shaders/compute_tess.hlsl"); 
        IDxcBlob* csBlob = shaders->getOrCompile("TessCS", computePath, L"CSMain", L"cs_6_2");

        D3D12_COMPUTE_PIPELINE_STATE_DESC computeDesc = {};
        computeDesc.pRootSignature = globalRS;
        computeDesc.CS = { csBlob->GetBufferPointer(), csBlob->GetBufferSize() };
        device->getNativeDevice()->CreateComputePipelineState(&computeDesc, IID_PPV_ARGS(&computeTessPSO));
    }

    void ComputeTessellationPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        struct ComputeData { rgResourceHandle tessellatedVerts; };
        
        graph.addPass<ComputeData>("Compute_Tessellation",
            [&](rgBuilder& builder, ComputeData& data) {
                data.tessellatedVerts = builder.createBuffer("TessellatedCube", bufferDesc::structured(144, sizeof(vertex)));
                builder.writeCompute(data.tessellatedVerts); 
            },
            [this, ctx](const ComputeData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                bindlessIndex uavIdx = rgCtx.getUav(data.tessellatedVerts);

                cmdList.setPipelineState(computeTessPSO.Get());
                cmdList.setComputeRootSignature(globalRootSignature);
                
                auto globalHeapStart = ctx.device->getRegistry()->getHeap()->GetGPUDescriptorHandleForHeapStart();
                cmdList.setComputeRootDescriptorTable(2, globalHeapStart); 
                cmdList.setComputeRootDescriptorTable(3, globalHeapStart); 
                cmdList.setComputeRootDescriptorTable(4, globalHeapStart); 
                cmdList.setComputeRootDescriptorTable(5, globalHeapStart); 

                struct ComputeParams { uint32_t vIdx=0, iIdx=0, uIdx=0, pad=0; } params;

                auto meshView = ctx.registry->view<core::MeshComponent>();
                for(auto entity : meshView) {
                    auto& mesh = meshView.get<core::MeshComponent>(entity);
                    params.vIdx = mesh.vbSrvIndex;
                    params.iIdx = mesh.ibSrvIndex;
                    break; 
                }
                
                params.uIdx = uavIdx.index;
                cmdList.setComputeRoot32BitConstants(0, 4, &params, 0);
                cmdList.dispatch(1, 1, 1); 
            }
        );
    }

    // === OUTPUT PASS (COPY + UI + PRESENT) ===
    void OutputPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        
        struct CopyData { rgResourceHandle src, dst; };
        graph.addPass<CopyData>("Debug_Copy_Pass",
            [&](rgBuilder& builder, CopyData& data) {
                std::string srcName = (g_viewMode.asEnum() == 1) ? "GBuffer_Normal" : "GBuffer_Albedo";
                data.src = builder.getTexture(srcName);
                data.dst = builder.importResource("BackBuffer", ctx.currentBackBuffer, D3D12_RESOURCE_STATE_PRESENT);
                
                builder.readCopySrc(data.src);
                builder.writeCopyDest(data.dst);
            },
            [=](const CopyData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                cmdList.getGraphicsCommandList()->CopyResource(rgCtx.getResource(data.dst)->getNative(), rgCtx.getResource(data.src)->getNative());
            }
        );

        struct UIData { rgResourceHandle target; };
        graph.addPass<UIData>("UI_Pass",
            [&](rgBuilder& builder, UIData& data) {
                data.target = builder.getTexture("BackBuffer");
                builder.writeRenderTarget(data.target);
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