#include "renderer/passes/indirectVoxelPass.h"
#include "renderer/passes/rasterLodTrace.h"
#include "renderer/terrainDiagnostics.h"
#include "renderer/vertex.h"
#include "iRenderPipeline.h"
#include "core/renderContracts.h"
#include "core/terrainVertex.h"
#include "rhi/pipeline/commandSignatureBuilder.h"
#include "core/logger.h"

#include "renderer/terrainLighting.h"
#include <cstring>
#ifdef VOXEL_DX12_ONLY
#include "renderer/passes/pageMaskTrace.h"
#include "dxcompute/sectionClip.h"
#include "renderer/passes/pageCull.h"
#include <fstream>
#include <iomanip>
#endif

namespace renderer {
    IndirectVoxelPass::IndirectVoxelPass(compute::render::VoxelRenderManager* voxelRenderer) : iRenderPass("IndirectVoxelPass"), voxelManager(voxelRenderer), lighting(std::make_shared<TerrainLighting>()) {}

    bool IndirectVoxelPass::isEnabled(const RenderContext& ) const {
        return voxelManager != nullptr && voxelManager->isDataReady();
    }

    void IndirectVoxelPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        rootSignature = globalRS;

        std::wstring shaderPath = core::getAssetFullPath(L"shaders/voxel_shell.hlsl");

        std::vector<D3D12_INPUT_ELEMENT_DESC> meshInputLayout = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 0,  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 36, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TANGENT",  0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 48, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }
        };

        std::vector<rhi::ShaderMacro> vertexDefines;
#ifdef VOXEL_DX12_ONLY
        cull = std::make_shared<PageCull>(device);
        const auto stride = core::terrainVertexBytes(device->integratedProfile());
        if (stride != 60) {
            vertexDefines.push_back({L"ISOLITH_VERTEX_BYTES", std::to_wstring(stride)});
            // Match computeMesh.hlsl. Preserve the position at byte zero in
            // every variant, including the depth-only shadow input.
            if (stride == 48) {
                meshInputLayout.pop_back();
            } else {
                meshInputLayout.resize(1);
                if (stride == 32)
                    meshInputLayout.push_back({"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,
                        0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0});
                meshInputLayout.push_back({"NORMAL", 0,
                    stride == 16 ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R32G32B32_FLOAT,
                    0, stride == 32 ? 20u : 12u, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0});
            }
        }
#endif
        lighting->initialize(device, pManager, meshInputLayout, globalRS, vertexDefines);
        std::vector<rhi::ShaderMacro> meshDefines;
        if (rasterLodPath() || traceTerrainOwners()) meshDefines.push_back({L"ISOLITH_RASTER_LOD", L"1"});
#ifdef VOXEL_DX12_ONLY
        if(traceTerrainOwners())
            meshDefines.push_back({L"ISOLITH_GEO_OWNERS",L"1"});
        if(traceTerrainDepth()) meshDefines.push_back({L"ISOLITH_GEO_DEPTH",L"1"});
#endif

        shellMeshPSO = pManager->getGraphicsPSO("VoxelShellMeshPSO",
            { shaderPath, L"VSMainMesh", L"vs_6_2", vertexDefines },
            { shaderPath, L"PSMainMesh", L"ps_6_2", meshDefines },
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

        const std::vector<DXGI_FORMAT> gbufferFormats = {
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            DXGI_FORMAT_R16G16_FLOAT
        };

        tileWireframePSO = pManager->getGraphicsPSO("VoxelTileWireframePSO",
            { shaderPath, L"VSMain", L"vs_6_2", {} },
            { shaderPath, L"PSMain", L"ps_6_2", {} },
            {},
            gbufferFormats,
            device->getDepthFormat(),
            rhi::RenderStateDesc::Wireframe()
        );

        shaderPath = core::getAssetFullPath(L"shaders/voxel_shell.hlsl");

        shellMeshWireframePSO = pManager->getGraphicsPSO("VoxelShellMeshWireframePSO",
            { shaderPath, L"VSMainMesh", L"vs_6_2", vertexDefines },
            { shaderPath, L"PSMainMesh", L"ps_6_2", meshDefines },
            meshInputLayout,
            gbufferFormats,
            device->getDepthFormat(),
            rhi::RenderStateDesc::Wireframe()
        );

        shellMeshSolidPSO = pManager->getGraphicsPSO("VoxelShellMeshSolidPSO",
            { shaderPath, L"VSMainMesh",      L"vs_6_2", vertexDefines },
            { shaderPath, L"PSMainMeshSolid", L"ps_6_2", meshDefines },
            meshInputLayout,
            gbufferFormats,
            device->getDepthFormat()
        );

        shellMeshSolidWireframePSO = pManager->getGraphicsPSO("VoxelShellMeshSolidWireframePSO",
            { shaderPath, L"VSMainMesh",      L"vs_6_2", vertexDefines },
            { shaderPath, L"PSMainMeshSolid", L"ps_6_2", meshDefines },
            meshInputLayout,
            gbufferFormats,
            device->getDepthFormat(),
            rhi::RenderStateDesc::Wireframe()
        );

#ifdef VOXEL_DX12_ONLY
        // Keep the normal camera shaders unchanged when sectioning is off.
        auto clipped = vertexDefines;
        clipped.push_back({L"ISOLITH_SECTION_CLIP", L"1"});
        auto clipPixels = meshDefines;
        clipPixels.push_back({L"ISOLITH_BOX_CLIP", L"1"});
        clippedMeshPSO = pManager->getGraphicsPSO("ClippedVoxelMesh",
            {shaderPath,L"VSMainMesh",L"vs_6_2",clipped},
            {shaderPath,L"PSMainMeshSolid",L"ps_6_2",clipPixels},
            meshInputLayout,gbufferFormats,device->getDepthFormat());
        clippedWirePSO = pManager->getGraphicsPSO("ClippedVoxelWire",
            {shaderPath,L"VSMainMesh",L"vs_6_2",clipped},
            {shaderPath,L"PSMainMeshSolid",L"ps_6_2",clipPixels},
            meshInputLayout,gbufferFormats,device->getDepthFormat(),rhi::RenderStateDesc::Wireframe());
        auto capState = rhi::RenderStateDesc::Opaque();
        capState.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        const std::vector<rhi::ShaderMacro> capDefines{{L"ISOLITH_SECTION_CAP",L"1"}};
        sectionCapPSO = pManager->getGraphicsPSO("VoxelSectionCap",
            {shaderPath,L"VSSection",L"vs_6_2",capDefines},
            {shaderPath,L"PSSection",L"ps_6_2",capDefines},
            {},gbufferFormats,device->getDepthFormat(),capState);
#endif

        const rhi::RenderStateDesc coarseFadeState = rhi::RenderStateDesc::OpaqueDepthBiased(
            rhi::RenderStateDesc::kLodFadeDepthBias, rhi::RenderStateDesc::kLodFadeSlopeScaledBias);

        shellMeshCoarseFadePSO = pManager->getGraphicsPSO("VoxelShellMeshCoarseFadePSO",
            { shaderPath, L"VSMainMesh", L"vs_6_2", vertexDefines },
            { shaderPath, L"PSMainMesh", L"ps_6_2", meshDefines },
            meshInputLayout,
            gbufferFormats,
            device->getDepthFormat(),
            coarseFadeState
        );

        rhi::RenderStateDesc coarseFadeWireframe = coarseFadeState;
        coarseFadeWireframe.rasterizer.FillMode = D3D12_FILL_MODE_WIREFRAME;
        coarseFadeWireframe.rasterizer.CullMode = D3D12_CULL_MODE_NONE;

        shellMeshCoarseFadeWireframePSO = pManager->getGraphicsPSO("VoxelShellMeshCoarseFadeWireframePSO",
            { shaderPath, L"VSMainMesh", L"vs_6_2", vertexDefines },
            { shaderPath, L"PSMainMesh", L"ps_6_2", meshDefines },
            meshInputLayout,
            gbufferFormats,
            device->getDepthFormat(),
            coarseFadeWireframe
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
#ifndef VOXEL_DX12_ONLY
        const bool cachedMesh = voxelManager->hasCachedMesh();

#endif
        struct VoxelData {
            rgResourceHandle meshChunkCmds[compute::svo::SVO_MAX_LODS];
            rgResourceHandle tileArgs;
            rgResourceHandle tileInstances;
            rgResourceHandle ownerDepth;

            rgResourceHandle albedo;
            rgResourceHandle normal;
            rgResourceHandle emissive;
            rgResourceHandle worldPos;
            rgResourceHandle velocity;
            rgResourceHandle depth;
        };

        graph.addPass<VoxelData>("Render_Voxel_Shells_And_Tiles",
            [&](rgBuilder& builder, VoxelData& data) {
#ifdef VOXEL_DX12_ONLY
                auto* args = voxelManager->commands;
                data.meshChunkCmds[0] = builder.importResource("MeshCommands", args, args->getState());
                builder.readIndirect(data.meshChunkCmds[0]);
                if(traceTerrainDepth()) {
                    data.ownerDepth=builder.getBuffer("TraceOwnerDepth");
                    builder.writeCompute(data.ownerDepth);
                }
#else
                rhi::gpuBuffer* tileArgsBuf = voxelManager->getDxTileArgs();
                rhi::gpuBuffer* tileInstBuf = voxelManager->getDxTileInstance();

                data.tileArgs = builder.importResource("TileIndirectArgs", tileArgsBuf, tileArgsBuf->getState());
                data.tileInstances = builder.importResource("TileInstances", tileInstBuf, tileInstBuf->getState());

                builder.readIndirect(data.tileArgs);
                builder.readCompute(data.tileInstances);

                if (cachedMesh) {
                    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                        rhi::gpuBuffer* cmdBuf = voxelManager->getDxMeshChunkCommands(lod);
                        data.meshChunkCmds[lod] = builder.importResource(
                            "MeshChunkCommands_LOD" + std::to_string(lod), cmdBuf, cmdBuf->getState());
                        builder.readIndirect(data.meshChunkCmds[lod]);
                    }
                }

#endif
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
                    jitter = terrainJitter(ctx.absoluteFrameCount, ctx.renderWidth, ctx.renderHeight);
                }

                DirectX::XMMATRIX jitteredProj = ctx.projMatrix;
                jitteredProj.r[2].m128_f32[0] += jitter.x;
                jitteredProj.r[2].m128_f32[1] += jitter.y;

#ifdef VOXEL_DX12_ONLY
                const auto& config = voxelManager->world;
#else
                const bool cachedMesh = voxelManager->hasCachedMesh();
                auto config = voxelManager->getWorldConfig();
#endif
                VoxelWorldData voxelData = {};
                voxelData.gridDimensionsX = config.gridX;
                voxelData.gridDimensionsY = config.gridY;
                voxelData.gridDimensionsZ = config.gridZ;
                voxelData.voxelPageSize   = 32;
                voxelData.worldMin        = config.worldMin;
                voxelData.voxelSize       = config.getVoxelSizeX();
#ifdef VOXEL_DX12_ONLY
                voxelData.sectionClip = dxcompute::sectionClip();
                const dxcompute::BoxClip box(core::fields::overlay().box);
                voxelData.isolationLo = box.lo;
                voxelData.isolationHi = box.hi;
                const auto clip = voxelData.sectionClip;
                const bool section = clip.x || clip.y || clip.z || box.lo.w;
#endif
                ctx.bindVoxelWorldData(cmdList, voxelData);

                rhi::GraphicsDetail terrainQuery(cmdList.getGraphicsCommandList(), "GBuffer terrain", true);
                vgtrace::Scope selection("Camera selection and draw recording");
                const bool wireframe = isWireframeMode(ctx.viewMode);

#ifndef VOXEL_DX12_ONLY
                cmdList.setPipelineState(wireframe ? tileWireframePSO.Get() : tilePSO.Get());

                MaterialData tileMat = {};
                tileMat.albedoColor = { 0.4f, 0.4f, 0.4f, 1.0f };
                tileMat.roughness = 0.95f;
                tileMat.metallic = 0.0f;
                tileMat.heightTexIdx = voxelManager->getHeightmapSrvIndex();
                tileMat.heightScale = voxelManager->getHeightmapScale();
                ctx.bindMaterialData(cmdList, tileMat);

                DirectX::XMMATRIX tileModelMat = voxelManager->getWorldMatrix(0);
                SceneData tileSceneData = {};
                tileSceneData.model = DirectX::XMMatrixTranspose(tileModelMat);
                tileSceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                tileSceneData.proj  = DirectX::XMMatrixTranspose(jitteredProj);
                tileSceneData.mvp   = DirectX::XMMatrixTranspose(tileModelMat * ctx.viewMatrix * jitteredProj);
                tileSceneData.prevMvp = DirectX::XMMatrixTranspose(tileModelMat * ctx.prevViewMatrix * ctx.prevProjMatrix);
                tileSceneData.jitter = jitter;
                ctx.bindSceneData(cmdList, tileSceneData);

                PushConstants tileConstants = {};
                tileConstants.vbIdx = voxelManager->getTileSrvIndex();
                tileConstants.extraData = 0;
                cmdList.pushGraphicsConstants(tileConstants);

                cmdList.getGraphicsCommandList()->IASetIndexBuffer(voxelManager->getPatchIndexBufferView());

                gpuResource* tileArgBuf = rgCtx.getResource(data.tileArgs);
                cmdList.executeIndirect(cmdSigDrawIndexedInstanced.Get(), 1, tileArgBuf, 0);

#endif
                MaterialData shellMat = {};
                shellMat.albedoColor = { 0.8f, 0.8f, 0.8f, 1.0f };
                shellMat.roughness = 0.8f;
                shellMat.metallic = 0.0f;
#ifdef VOXEL_DX12_ONLY
                shellMat.albedoTexIdx = voxelManager->albedo;
                shellMat.normalTexIdx = voxelManager->normal;
#endif
                ctx.bindMaterialData(cmdList, shellMat);

#ifdef VOXEL_DX12_ONLY
                auto* list = cmdList.getGraphicsCommandList();
                list->IASetVertexBuffers(0, 1, &voxelManager->view);
                list->IASetIndexBuffer(nullptr);
                auto* cameraPSO = section
                    ? (wireframe ? clippedWirePSO.Get() : clippedMeshPSO.Get())
                    : (wireframe ? shellMeshSolidWireframePSO.Get() : shellMeshSolidPSO.Get());
                cmdList.setPipelineState(cameraPSO);
                PageMaskTrace cameraMask(*voxelManager);
                cull->begin(ctx,*voxelManager);
                auto modelFor = [&](unsigned lod) {
                    const float step = config.getVoxelSizeX() * (1u << lod);
                    return DirectX::XMMatrixScaling(step,step,step) * DirectX::XMMatrixTranslation(
                        config.worldMin.x,config.worldMin.y,config.worldMin.z);
                };
                const bool compactCamera = cull->filter(ctx,cmdList,*voxelManager,1,
                    cameraPSO,
                    [&](unsigned lod) {
                        return DirectX::XMMatrixTranspose(modelFor(lod)*ctx.viewMatrix*jitteredProj);
                    });
                auto* commands = rgCtx.getResource(data.meshChunkCmds[0]);
                std::ofstream projections;
                if(ctx.captureOutput && voxelManager->traceMasks) {
                    projections.open(*ctx.captureOutput+".mvp");
                    projections << std::setprecision(9);
                }
                // Independent experiment. Only change the order of whole LOD ranges
                // for opaque camera draws. Preserve cut selection and per-range order.
                static const bool nearFirst=core::renderingOption("ISOLITH_NEAR_FIRST", ctx.device->integratedProfile())!=0;
                const auto& ranges=voxelManager->ranges;
                // Owner tracing splits existing ranges. Reverse whole LOD
                // ranges only, preserving equal-depth arbitration within each.
                size_t groupEnd=ranges.size(),groupBegin=groupEnd,ordinal=groupEnd;
                for (size_t r=0; r<ranges.size(); ++r) {
                    if(nearFirst && ordinal==groupEnd) {
                        groupEnd=groupBegin;
                        groupBegin=groupEnd-1;
                        while(groupBegin && ranges[groupBegin-1].lod==ranges[groupEnd-1].lod)
                            --groupBegin;
                        ordinal=groupBegin;
                    }
                    const auto& range=ranges[nearFirst ? ordinal++ : r];
                    const uint32_t lod = range.lod;
                    if (!voxelManager->drawsLod(lod)) continue;
                    const float step = config.getVoxelSizeX() * (1u << lod);
                    auto modelMat = DirectX::XMMatrixScaling(step, step, step) *
                        DirectX::XMMatrixTranslation(config.worldMin.x, config.worldMin.y, config.worldMin.z);
#else
                const bool drawSmoothMesh = voxelManager->isSmoothMeshEnabled();

                for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                    // Isolation filter. Skipped at the DRAW, not upstream: everything this
                    // cascade needs is still requested, resident and meshed, so what is
                    // left on screen is that cascade's real coverage rather than a
                    // different world with fewer cascades in it.
                    if (!voxelManager->drawsLod(lod)) continue;

                    if (drawSmoothMesh && !cachedMesh && !voxelManager->hasSmoothMesh(lod)) continue;

                    DirectX::XMMATRIX modelMat = voxelManager->getWorldMatrix(lod);

#endif
                    SceneData sceneData = {};
                    sceneData.model = DirectX::XMMatrixTranspose(modelMat);
                    sceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                    sceneData.proj  = DirectX::XMMatrixTranspose(jitteredProj);
                    sceneData.mvp = DirectX::XMMatrixTranspose(modelMat * ctx.viewMatrix * jitteredProj);
                    sceneData.prevMvp = DirectX::XMMatrixTranspose(modelMat * ctx.prevViewMatrix * ctx.prevProjMatrix);
                    sceneData.jitter = jitter;

                    ctx.bindSceneData(cmdList, sceneData);

#ifdef VOXEL_DX12_ONLY
                    PushConstants constants = {};
                    constants.chunkId=range.traceOwner;
                    if(data.ownerDepth.isValid()) {
                        constants.vbIdx=ctx.renderWidth;
                        constants.materialId=rgCtx.getUavIndex(data.ownerDepth);
                    }
                    constants.extraData = packVoxelMeshDebug(
                        static_cast<VoxelMeshDebugMode>(voxelManager->meshDebugMode()), lod, 0);
                    cmdList.pushGraphicsConstants(constants);
                    if(projections.is_open()) {
                        DirectX::XMFLOAT4X4 m;
                        DirectX::XMStoreFloat4x4(&m,sceneData.mvp);
                        projections << voxelManager->traceTick << ' ' << lod;
                        for(auto& row:m.m) for(float value:row) projections << ' ' << value;
                        projections << '\n';
                    }
                    cameraMask.test(range,sceneData.mvp);
                    if (compactCamera) {
                        cameraMask.compact(range);
                        cull->draw(cmdList,cmdSigDrawInstanced.Get(),range.first,range.count);
                        continue;
                    }
                    const auto draw = [&](unsigned first, unsigned count) {
                        cameraMask.submit(first,count);
                        cmdList.executeIndirect(cmdSigDrawInstanced.Get(), count, commands,
                                                UINT64(first)*sizeof(D3D12_DRAW_ARGUMENTS));
                    };
                    const auto& centers = voxelManager->gridCenters;
                    const unsigned end = range.first + range.count;
                    if (!voxelManager->clipCamera || end > centers.size()) {
                        draw(range.first, range.count);
                        continue;
                    }
                    // D3D clip half-spaces from the actual jittered projection.
                    // Body cells span [0,32]. Include two extra cells on every
                    // face for contour closure and floating point roundoff.
                    using namespace DirectX;
                    const auto& m = sceneData.mvp.r;
                    XMFLOAT4 planes[6];
                    XMStoreFloat4(&planes[0], XMVectorAdd(m[3],m[0]));
                    XMStoreFloat4(&planes[1], XMVectorSubtract(m[3],m[0]));
                    XMStoreFloat4(&planes[2], XMVectorAdd(m[3],m[1]));
                    XMStoreFloat4(&planes[3], XMVectorSubtract(m[3],m[1]));
                    XMStoreFloat4(&planes[4], m[2]);
                    XMStoreFloat4(&planes[5], XMVectorSubtract(m[3],m[2]));
                    for (auto& plane : planes)
                        plane.w += 18.f*(fabsf(plane.x)+fabsf(plane.y)+fabsf(plane.z));
                    unsigned first = range.first;
                    for (unsigned i = first; i < end; ++i) {
                        const auto& c = centers[i];
                        for (const auto& p : planes) {
                            if (p.x*c.x+p.y*c.y+p.z*c.z+p.w < 0.f) {
                                if (i > first) draw(first,i-first);
                                first = i+1;
                                break;
                            }
                        }
                    }
                    if (end > first) draw(first,end-first);
#else
                    if (drawSmoothMesh && cachedMesh) {
                        const uint32_t cmdCount = voxelManager->getMeshChunkCommandCount(lod);
                        if (cmdCount == 0) continue;

                        D3D12_VERTEX_BUFFER_VIEW vbView = {};
                        vbView.BufferLocation = voxelManager->getCachedMeshVB();
                        vbView.StrideInBytes  = sizeof(vertex);
                        vbView.SizeInBytes    = voxelManager->getCachedMeshPoolVertices() * sizeof(vertex);
                        if (vbView.BufferLocation == 0 || vbView.SizeInBytes == 0) continue;

                        cmdList.getGraphicsCommandList()->IASetVertexBuffers(0, 1, &vbView);
                        cmdList.getGraphicsCommandList()->IASetIndexBuffer(nullptr);

                        gpuResource* cmdBuf = rgCtx.getResource(data.meshChunkCmds[lod]);

                        const compute::render::MeshLodBlend blend = voxelManager->meshLodBlend(lod);

                        const uint32_t debugMode = voxelManager->meshDebugMode();

                        struct Group {
                            uint32_t first, count, side;
                            float boundary;
                            ID3D12PipelineState* pso;
                            uint32_t drawClass;
                        };

                        Group groups[5] = {};
                        uint32_t groupCount = 0;

                        ID3D12PipelineState* const solidPso =
                            wireframe ? shellMeshSolidWireframePSO.Get() : shellMeshSolidPSO.Get();

                        if (debugMode == 0) {
                            groups[groupCount++] = { 0, blend.solidCount, 0u, 0.0f, solidPso, 0u };
                        } else {
                            const uint32_t layerFirst    = blend.proceduralCount;
                            const uint32_t fallbackFirst = layerFirst + blend.layerCount;

                            groups[groupCount++] = { 0,             blend.proceduralCount, 0u, 0.0f, solidPso, 0u };
                            groups[groupCount++] = { layerFirst,    blend.layerCount,      0u, 0.0f, solidPso, 1u };
                            groups[groupCount++] = { fallbackFirst, blend.fallbackCount,   0u, 0.0f, solidPso, 2u };
                        }

                        groups[groupCount++] = {
                            blend.solidCount, blend.fadeOutCount, 1u, blend.fadeOutBoundary,
                            wireframe ? shellMeshWireframePSO.Get() : shellMeshPSO.Get(), 0u };
                        groups[groupCount++] = {
                            blend.solidCount + blend.fadeOutCount, blend.fadeInCount, 2u, blend.fadeInBoundary,
                            wireframe ? shellMeshCoarseFadeWireframePSO.Get() : shellMeshCoarseFadePSO.Get(), 0u };

                        for (uint32_t g = 0; g < groupCount; ++g) {
                            const Group& group = groups[g];
                            if (group.count == 0) continue;

                            cmdList.setPipelineState(group.pso);

                            PushConstants meshConstants = {};
                            meshConstants.vbIdx = group.side;

                            std::memcpy(&meshConstants.chunkId,    &group.boundary,  sizeof(float));
                            std::memcpy(&meshConstants.materialId, &blend.halfWidth, sizeof(float));
                            meshConstants.extraData = packVoxelMeshDebug(
                                static_cast<VoxelMeshDebugMode>(debugMode), lod, group.drawClass);
                            cmdList.pushGraphicsConstants(meshConstants);

                            cmdList.executeIndirect(cmdSigDrawInstanced.Get(), group.count, cmdBuf,
                                                    (UINT64)group.first * sizeof(D3D12_DRAW_ARGUMENTS));
                        }

                    } else if (drawSmoothMesh) {
                        cmdList.setPipelineState(wireframe ? shellMeshSolidWireframePSO.Get()
                                                           : shellMeshSolidPSO.Get());

                        D3D12_VERTEX_BUFFER_VIEW vbView = {};
                        vbView.BufferLocation = voxelManager->getSmoothMeshVB(lod);
                        vbView.StrideInBytes = sizeof(vertex);
                        vbView.SizeInBytes = voxelManager->getSmoothMeshVertexCount(lod) * sizeof(vertex);

                        D3D12_INDEX_BUFFER_VIEW ibView = {};
                        ibView.BufferLocation = voxelManager->getSmoothMeshIB(lod);
                        ibView.Format = DXGI_FORMAT_R32_UINT;
                        ibView.SizeInBytes = voxelManager->getSmoothMeshIndexCount(lod) * sizeof(uint32_t);

                        cmdList.getGraphicsCommandList()->IASetVertexBuffers(0, 1, &vbView);
                        cmdList.getGraphicsCommandList()->IASetIndexBuffer(&ibView);

                        PushConstants smoothConstants = {};
                        if (rasterLodPath()) smoothConstants.extraData = (lod & 15u) << 4;
                        cmdList.pushGraphicsConstants(smoothConstants);

                        cmdList.drawIndexedInstanced(voxelManager->getSmoothMeshIndexCount(lod), 1, 0, 0, 0);

                    }

#endif
                }

#ifdef VOXEL_DX12_ONLY
                cameraMask.emit("GBuffer terrain",ctx.renderWidth*ctx.renderHeight);
                if (section && !voxelManager->sections.empty()) {
                    // Depth-tested with the rest of the GBuffer, before PageID,
                    // W6, grass and any field overlay. No terrain edit or readback.
                    rhi::GraphicsDetail capQuery(list, "Section cap");
                    cmdList.setPipelineState(sectionCapPSO.Get());
                    SceneData capScene{};
                    capScene.mvp = DirectX::XMMatrixTranspose(ctx.viewMatrix * jitteredProj);
                    capScene.prevMvp = DirectX::XMMatrixTranspose(ctx.prevViewMatrix * ctx.prevProjMatrix);
                    capScene.jitter = jitter;
                    ctx.bindSceneData(cmdList,capScene);
                    PushConstants cap{};
                    for (const auto& range : voxelManager->sections) {
                        cap.vbIdx = range.srv;
                        cap.chunkId = range.first;
                        cap.materialId = range.face;
                        cmdList.pushGraphicsConstants(cap);
                        cmdList.drawInstanced(6,range.count,0,0);
                    }
                }
#endif
                selection.finish();
                terrainQuery.finish();
                // Reuse the complete spatial cover, including behind-camera chunks.
                // No Vista feedback or new residency requests from these draws.
                bool stableCover = false;
#ifdef VOXEL_DX12_ONLY
                stableCover = voxelManager->stableCover;
#endif
                lighting->capture(ctx,cmdList,stableCover,[&](DirectX::XMMATRIX vp, int cascade,
                                                   const LightingData& capture, ID3D12PipelineState* restore) {
#ifdef VOXEL_DX12_ONLY
                    const bool compactLight = cull->filter(ctx,cmdList,*voxelManager,cascade<0 ? 4 : 2,
                        restore,[&](unsigned lod) { return DirectX::XMMatrixTranspose(modelFor(lod)*vp); },
                        cascade<0 ? &capture : nullptr);
#endif
                    auto draw = [&](DirectX::XMMATRIX transform, uint32_t count,
                                    gpuResource* args, uint32_t first) {
                        if (!count) return;
                        SceneData scene{};
                        scene.model = DirectX::XMMatrixTranspose(transform);
                        scene.mvp = DirectX::XMMatrixTranspose(transform * vp);
                        ctx.bindSceneData(cmdList,scene);
#ifdef VOXEL_DX12_ONLY
                        if (compactLight) {
                            cull->draw(cmdList,cmdSigDrawInstanced.Get(),first,count);
                            return;
                        }
#endif
                        cmdList.executeIndirect(cmdSigDrawInstanced.Get(),count,args,
                            UINT64(first)*sizeof(D3D12_DRAW_ARGUMENTS));
                    };
#ifdef VOXEL_DX12_ONLY
                    PageMaskTrace mask(*voxelManager);
                    for (const auto& range : voxelManager->ranges) {
                        float s = config.getVoxelSizeX() * (1u << range.lod);
                        const auto model = DirectX::XMMatrixScaling(s,s,s) * DirectX::XMMatrixTranslation(
                            config.worldMin.x, config.worldMin.y, config.worldMin.z);
                        if (voxelManager->traceMasks) {
                            mask.test(range,DirectX::XMMatrixTranspose(model*vp),cascade<0 ? &capture : nullptr);
                            if (compactLight) mask.compact(range);
                            else mask.submit(range.first,range.count);
                        }
                        draw(model,range.count,commands,range.first);
                    }
                    static constexpr const char* labels[]={"Shadow 0","Shadow 1","Shadow 2","Shadow 3"};
                    const auto side=cascade<0 ? 2*capture.captureGrid : unsigned(gLightingSettings.resolution);
                    mask.emit(cascade<0 ? "GI Capture" : labels[cascade],side*side);
#else
                    if (!cachedMesh) {
                        for (uint32_t lod=0; lod<compute::svo::SVO_LEGACY_LODS; ++lod) {
                            if (!voxelManager->hasSmoothMesh(lod)) continue;
                            const UINT count=voxelManager->getSmoothMeshIndexCount(lod);
                            D3D12_VERTEX_BUFFER_VIEW vb{voxelManager->getSmoothMeshVB(lod),
                                UINT(voxelManager->getSmoothMeshVertexCount(lod)*sizeof(vertex)), sizeof(vertex)};
                            D3D12_INDEX_BUFFER_VIEW ib{voxelManager->getSmoothMeshIB(lod),
                                UINT(count*sizeof(uint32_t)), DXGI_FORMAT_R32_UINT};
                            auto transform=voxelManager->getWorldMatrix(lod);
                            SceneData scene{};
                            scene.model=DirectX::XMMatrixTranspose(transform);
                            scene.mvp=DirectX::XMMatrixTranspose(transform*vp);
                            ctx.bindSceneData(cmdList,scene);
                            cmdList.setVertexBuffers(0,1,&vb);
                            cmdList.setIndexBuffer(&ib);
                            cmdList.drawIndexedInstanced(count,1,0,0,0);
                        }
                        return;
                    }
                    D3D12_VERTEX_BUFFER_VIEW vb{voxelManager->getCachedMeshVB(),
                        UINT(voxelManager->getCachedMeshPoolVertices()*sizeof(vertex)), sizeof(vertex)};
                    if (!vb.BufferLocation || !vb.SizeInBytes) return;
                    cmdList.setVertexBuffers(0,1,&vb);
                    cmdList.setIndexBuffer(nullptr);
                    for (uint32_t lod=0; lod<compute::svo::SVO_MAX_LODS; ++lod)
                        draw(voxelManager->getWorldMatrix(lod),voxelManager->getMeshChunkCommandCount(lod),
                             rgCtx.getResource(data.meshChunkCmds[lod]),0);
#endif
                });
            }
        );
    }

    void IndirectVoxelPass::destroy() {
#ifdef VOXEL_DX12_ONLY
        clippedMeshPSO.Reset();
        clippedWirePSO.Reset();
        sectionCapPSO.Reset();
        cull.reset();
#endif
        shellMeshPSO.Reset();
        tilePSO.Reset();
        shellMeshWireframePSO.Reset();
        tileWireframePSO.Reset();
        shellMeshSolidPSO.Reset();
        shellMeshSolidWireframePSO.Reset();
        shellMeshCoarseFadePSO.Reset();
        shellMeshCoarseFadeWireframePSO.Reset();
        cmdSigDrawInstanced.Reset();
        cmdSigDrawIndexedInstanced.Reset();
        LOG_INFO("IndirectVoxelPass destroyed.");
    }
}
