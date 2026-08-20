#include "renderer/passes/indirectVoxelPass.h"
#include "renderer/vertex.h"
#include "iRenderPipeline.h"
#include "core/renderContracts.h"
#include "rhi/pipeline/commandSignatureBuilder.h"
#include "core/logger.h"

#include <cstring>

// r_voxelSmoothMesh is owned by VoxelRenderManager: it decides which
// representation gets extracted, so the draw side must read it from there rather
// than hold a second copy that could disagree.

namespace renderer {

    IndirectVoxelPass::IndirectVoxelPass(compute::render::VoxelRenderManager* voxelRenderer) : iRenderPass("IndirectVoxelPass"), voxelManager(voxelRenderer) {}

    bool IndirectVoxelPass::isEnabled(const RenderContext& /*ctx*/) const {
        return voxelManager != nullptr && voxelManager->isDataReady();
    }

    void IndirectVoxelPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        rootSignature = globalRS;

        std::wstring shaderPath = core::getAssetFullPath(L"shaders/voxel_shell.hlsl"); 
        
        // 1. PSO for instances (no Input Layout)
        shellPSO = pManager->getGraphicsPSO("VoxelShellPSO",
            { shaderPath, L"VSMain", L"vs_6_2", {} },
            { shaderPath, L"PSMain", L"ps_6_2", {} },
            {}, 
            { DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_FORMAT_R16G16_FLOAT }, 
            device->getDepthFormat()
        );

        // 2. [NEW] PSO for the classic mesh (with an Input Layout)
        std::vector<D3D12_INPUT_ELEMENT_DESC> meshInputLayout = {
            { "POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 0,  D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "COLOR",    0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT,       0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "NORMAL",   0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 36, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
            { "TANGENT",  0, DXGI_FORMAT_R32G32B32_FLOAT,    0, 48, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 }
        };

        // PSMainMesh, not PSMain: the mesh path is the only one that cross-fades
        // between two cached cascades, and the Cubes path must keep a pixel
        // shader with no discard in it. See the header comment on PSMainMesh.
        shellMeshPSO = pManager->getGraphicsPSO("VoxelShellMeshPSO",
            { shaderPath, L"VSMainMesh", L"vs_6_2", {} },
            { shaderPath, L"PSMainMesh", L"ps_6_2", {} },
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

        // === WIREFRAME VARIANTS ===
        //
        // Same shaders, same formats, same command signatures -- only the
        // rasteriser state differs, so these still fill the G-buffer and the
        // deferred resolve treats them like any other geometry.
        //
        // gbufferFormats is spelled once here rather than a fourth and fifth
        // time: the three solid PSOs above each repeat the list, and a wireframe
        // variant whose formats drifted from its solid twin would fail PSO
        // creation at startup rather than draw wrongly, but it is still a list
        // worth not copying again.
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

        // Back to the shell shader: shaderPath was reassigned to voxel_tile.hlsl
        // above, and the two shell pipelines below are compiled from
        // voxel_shell.hlsl.
        shaderPath = core::getAssetFullPath(L"shaders/voxel_shell.hlsl");

        shellWireframePSO = pManager->getGraphicsPSO("VoxelShellWireframePSO",
            { shaderPath, L"VSMain", L"vs_6_2", {} },
            { shaderPath, L"PSMain", L"ps_6_2", {} },
            {},
            gbufferFormats,
            device->getDepthFormat(),
            rhi::RenderStateDesc::Wireframe()
        );

        shellMeshWireframePSO = pManager->getGraphicsPSO("VoxelShellMeshWireframePSO",
            { shaderPath, L"VSMainMesh", L"vs_6_2", {} },
            { shaderPath, L"PSMainMesh", L"ps_6_2", {} },
            meshInputLayout,
            gbufferFormats,
            device->getDepthFormat(),
            rhi::RenderStateDesc::Wireframe()
        );

        // ── The two extra cached-mesh pipelines; see the header for why ───────
        //
        // Same VS, same formats, same command signature. Only the pixel shader
        // (solid: no discard) and the rasteriser's depth bias (coarse fade)
        // differ, so all three groups still come out of one command buffer with
        // no rebinding beyond SetPipelineState.
        shellMeshSolidPSO = pManager->getGraphicsPSO("VoxelShellMeshSolidPSO",
            { shaderPath, L"VSMainMesh",      L"vs_6_2", {} },
            { shaderPath, L"PSMainMeshSolid", L"ps_6_2", {} },
            meshInputLayout,
            gbufferFormats,
            device->getDepthFormat()
        );

        shellMeshSolidWireframePSO = pManager->getGraphicsPSO("VoxelShellMeshSolidWireframePSO",
            { shaderPath, L"VSMainMesh",      L"vs_6_2", {} },
            { shaderPath, L"PSMainMeshSolid", L"ps_6_2", {} },
            meshInputLayout,
            gbufferFormats,
            device->getDepthFormat(),
            rhi::RenderStateDesc::Wireframe()
        );

        const rhi::RenderStateDesc coarseFadeState = rhi::RenderStateDesc::OpaqueDepthBiased(
            rhi::RenderStateDesc::kLodFadeDepthBias, rhi::RenderStateDesc::kLodFadeSlopeScaledBias);

        shellMeshCoarseFadePSO = pManager->getGraphicsPSO("VoxelShellMeshCoarseFadePSO",
            { shaderPath, L"VSMainMesh", L"vs_6_2", {} },
            { shaderPath, L"PSMainMesh", L"ps_6_2", {} },
            meshInputLayout,
            gbufferFormats,
            device->getDepthFormat(),
            coarseFadeState
        );

        rhi::RenderStateDesc coarseFadeWireframe = coarseFadeState;
        coarseFadeWireframe.rasterizer.FillMode = D3D12_FILL_MODE_WIREFRAME;
        coarseFadeWireframe.rasterizer.CullMode = D3D12_CULL_MODE_NONE;

        shellMeshCoarseFadeWireframePSO = pManager->getGraphicsPSO("VoxelShellMeshCoarseFadeWireframePSO",
            { shaderPath, L"VSMainMesh", L"vs_6_2", {} },
            { shaderPath, L"PSMainMesh", L"ps_6_2", {} },
            meshInputLayout,
            gbufferFormats,
            device->getDepthFormat(),
            coarseFadeWireframe
        );

        cmdSigDrawInstanced = rhi::commandSignatureBuilder()
            .addDrawInstanced()
            .build(device->getNativeDevice());

        // The cached Cubes path: one command per chunk, each carrying its own
        // base offset into the shared instance pool as a root constant.
        //
        // The constant is written into PushConstants::chunkId -- 32-bit offset
        // 1 of the b0 block -- which the shell vertex shader adds to
        // SV_InstanceID. StartInstanceLocation cannot serve here: it does not
        // reach SV_InstanceID, and the instances come from a StructuredBuffer
        // rather than through the input assembler, so nothing else in the draw
        // arguments can select a chunk's block.
        //
        // A root signature MUST be passed when a signature writes root
        // constants; D3D12 rejects the creation otherwise.
        cmdSigShellChunk = rhi::commandSignatureBuilder()
            .addConstant(static_cast<UINT>(rhi::GlobalRootSignatureSlot::PushConstants),
                         1 /* offsetof(PushConstants, chunkId) / 4 */, 1)
            .addDrawInstanced()
            .build(device->getNativeDevice(), globalRS);

        cmdSigDrawIndexedInstanced = rhi::commandSignatureBuilder()
            .addDrawIndexedInstanced() 
            .build(device->getNativeDevice());

        LOG_INFO("IndirectVoxelPass initialized successfully.");
    }

    void IndirectVoxelPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        // Resolved once here rather than per LOD in the execute lambda: the
        // answer must not change between the setup that declares the resources
        // and the execution that reads them, or the graph is asked for a
        // resource it was never told about.
        const bool cachedCubes = voxelManager->hasCachedCubes();
        const bool cachedMesh  = voxelManager->hasCachedMesh();

        struct VoxelData {
            rgResourceHandle shellChunkCmds[compute::svo::SVO_MAX_LODS];
            rgResourceHandle meshChunkCmds[compute::svo::SVO_MAX_LODS];
            rgResourceHandle tileArgs;
            rgResourceHandle tileInstances;
            
            rgResourceHandle albedo;
            rgResourceHandle normal;
            rgResourceHandle emissive;
            rgResourceHandle worldPos;
            rgResourceHandle velocity;
            rgResourceHandle depth;
        };

        graph.addPass<VoxelData>("Render_Voxel_Shells_And_Tiles",
            [&](rgBuilder& builder, VoxelData& data) {
                rhi::gpuBuffer* tileArgsBuf = voxelManager->getDxTileArgs();
                rhi::gpuBuffer* tileInstBuf = voxelManager->getDxTileInstance();

                data.tileArgs = builder.importResource("TileIndirectArgs", tileArgsBuf, tileArgsBuf->getState());
                data.tileInstances = builder.importResource("TileInstances", tileInstBuf, tileInstBuf->getState());

                builder.readIndirect(data.tileArgs);
                builder.readCompute(data.tileInstances);

                if (cachedCubes) {
                    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                        rhi::gpuBuffer* cmdBuf = voxelManager->getDxShellChunkCommands(lod);
                        data.shellChunkCmds[lod] = builder.importResource(
                            "ShellChunkCommands_LOD" + std::to_string(lod), cmdBuf, cmdBuf->getState());
                        builder.readIndirect(data.shellChunkCmds[lod]);
                    }
                }

                if (cachedMesh) {
                    for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                        rhi::gpuBuffer* cmdBuf = voxelManager->getDxMeshChunkCommands(lod);
                        data.meshChunkCmds[lod] = builder.importResource(
                            "MeshChunkCommands_LOD" + std::to_string(lod), cmdBuf, cmdBuf->getState());
                        builder.readIndirect(data.meshChunkCmds[lod]);
                    }
                }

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
            [this, ctx, cachedCubes, cachedMesh](const VoxelData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(rootSignature);
                cmdList.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());
                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

                DirectX::XMFLOAT2 jitter = { 0.0f, 0.0f };
                if (g_taaEnabled.asBool()) {
                    jitter = core::getJitter(ctx.absoluteFrameCount, ctx.renderWidth, ctx.renderHeight);
                }
                
                DirectX::XMMATRIX jitteredProj = ctx.projMatrix;
                jitteredProj.r[2].m128_f32[0] += jitter.x; 
                jitteredProj.r[2].m128_f32[1] += jitter.y;

                // ==========================================
                // VOXEL WORLD DATA BINDING (b4)
                // ==========================================
                auto config = voxelManager->getWorldConfig();
                VoxelWorldData voxelData = {};
                voxelData.gridDimensionsX = config.gridX;
                voxelData.gridDimensionsY = config.gridY;
                voxelData.gridDimensionsZ = config.gridZ;
                voxelData.voxelPageSize   = 32;
                voxelData.worldMin        = config.worldMin;
                voxelData.voxelSize       = config.getVoxelSizeX();
                ctx.bindVoxelWorldData(cmdList, voxelData);

                // Per frame, from the same ctx.viewMode every other G-buffer
                // pass reads -- see the note in GeometryPass.
                const bool wireframe = isWireframeMode(ctx.viewMode);

                // ==========================================
                // STAGE 1: TILE RENDERING (32x32 PATCHES)
                // ==========================================
                cmdList.setPipelineState(wireframe ? tileWireframePSO.Get() : tilePSO.Get());
                
                // 1. Material binding for the tiles (b2)
                MaterialData tileMat = {};
                tileMat.albedoColor = { 0.4f, 0.4f, 0.4f, 1.0f }; // Base stone color
                tileMat.roughness = 0.95f;
                tileMat.metallic = 0.0f;
                tileMat.heightTexIdx = voxelManager->getHeightmapSrvIndex(); // Texture from the SVO
                tileMat.heightScale = voxelManager->getHeightmapScale();     // Scale from the SVO
                ctx.bindMaterialData(cmdList, tileMat);

                // 2. Scene binding (b1)
                DirectX::XMMATRIX tileModelMat = voxelManager->getWorldMatrix(0); 
                SceneData tileSceneData = {};
                tileSceneData.model = DirectX::XMMatrixTranspose(tileModelMat);
                tileSceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                tileSceneData.proj  = DirectX::XMMatrixTranspose(jitteredProj);
                tileSceneData.mvp   = DirectX::XMMatrixTranspose(tileModelMat * ctx.viewMatrix * jitteredProj);
                tileSceneData.prevMvp = DirectX::XMMatrixTranspose(tileModelMat * ctx.prevViewMatrix * ctx.prevProjMatrix);
                tileSceneData.jitter = jitter;
                ctx.bindSceneData(cmdList, tileSceneData);

                // 3. Push Constants (b0)
                PushConstants tileConstants = {};
                tileConstants.vbIdx = voxelManager->getTileSrvIndex();      
                tileConstants.extraData = 0; // NO LONGER USED FOR HEIGHT
                cmdList.pushGraphicsConstants(tileConstants);

                cmdList.getGraphicsCommandList()->IASetIndexBuffer(voxelManager->getPatchIndexBufferView());

                gpuResource* tileArgBuf = rgCtx.getResource(data.tileArgs);
                cmdList.executeIndirect(cmdSigDrawIndexedInstanced.Get(), 1, tileArgBuf, 0);

                // ==========================================
                // STAGE 2: RENDER SHELL VOXELS OR THE SMOOTH MESH
                // ==========================================
                
                // Set up the default material for the voxels
                MaterialData shellMat = {};
                shellMat.albedoColor = { 0.8f, 0.8f, 0.8f, 1.0f };
                shellMat.roughness = 0.8f;
                shellMat.metallic = 0.0f;
                ctx.bindMaterialData(cmdList, shellMat);

                // Exactly one representation exists this frame; the other was never
                // extracted, so there is nothing of it to draw. Deciding once, up
                // front, keeps this loop from reintroducing the per-cascade guess
                // that the VRAM governor's per-chunk LODs invalidated.
                const bool drawSmoothMesh = voxelManager->isSmoothMeshEnabled();

                for (uint32_t lod = 0; lod < compute::svo::SVO_MAX_LODS; ++lod) {
                    // A cascade the governor granted nothing to draws nothing: its
                    // chunks are in another cascade's mesh, or were dropped to stay
                    // inside the budget. Only asked of the per-frame path -- the
                    // cached path's emptiness test is its own command count, and
                    // the two counters are unrelated.
                    if (drawSmoothMesh && !cachedMesh && !voxelManager->hasSmoothMesh(lod)) continue;

                    DirectX::XMMATRIX modelMat = voxelManager->getWorldMatrix(lod);

                    SceneData sceneData = {};
                    sceneData.model = DirectX::XMMatrixTranspose(modelMat);
                    sceneData.view  = DirectX::XMMatrixTranspose(ctx.viewMatrix);
                    sceneData.proj  = DirectX::XMMatrixTranspose(jitteredProj);
                    sceneData.mvp = DirectX::XMMatrixTranspose(modelMat * ctx.viewMatrix * jitteredProj);
                    sceneData.prevMvp = DirectX::XMMatrixTranspose(modelMat * ctx.prevViewMatrix * ctx.prevProjMatrix);
                    sceneData.jitter = jitter;

                    ctx.bindSceneData(cmdList, sceneData);

                    if (drawSmoothMesh && cachedMesh) {
                        // CACHED MARCHING CUBES: one command per chunk, out of
                        // one pool, non-indexed.
                        //
                        // The whole pool is bound once as the vertex buffer and
                        // every command reaches its own block through
                        // StartVertexLocation. That works here and cannot work
                        // for the Cubes path because these vertices go through
                        // the input assembler, where the draw arguments are
                        // allowed to name a base offset -- so no root constant
                        // and no per-chunk binding is needed, and the whole LOD
                        // is one ExecuteIndirect.
                        //
                        // NO INDEX BUFFER, and unsetting it is not tidiness: a
                        // stale index buffer view left over from the tile stage
                        // is bound state, and the debug layer flags a non-indexed
                        // draw far less loudly than it deserves.
                        const uint32_t cmdCount = voxelManager->getMeshChunkCommandCount(lod);
                        if (cmdCount == 0) continue;

                        D3D12_VERTEX_BUFFER_VIEW vbView = {};
                        vbView.BufferLocation = voxelManager->getCachedMeshVB();
                        vbView.StrideInBytes  = sizeof(vertex); // 60 bytes
                        vbView.SizeInBytes    = voxelManager->getCachedMeshPoolVertices() * sizeof(vertex);
                        if (vbView.BufferLocation == 0 || vbView.SizeInBytes == 0) continue;

                        cmdList.getGraphicsCommandList()->IASetVertexBuffers(0, 1, &vbView);
                        cmdList.getGraphicsCommandList()->IASetIndexBuffer(nullptr);

                        gpuResource* cmdBuf = rgCtx.getResource(data.meshChunkCmds[lod]);

                        // ══ THREE GROUPS, ONE COMMAND BUFFER ══════════════════
                        //
                        // The LOD's commands are ordered [SOLID | FADING OUT |
                        // FADING IN] by VoxelMeshCache::buildDrawLists(), so each
                        // group is a contiguous run reachable by a byte offset.
                        // They differ only in the push constants that tell
                        // PSMainMesh which half of the dither to keep -- so this
                        // is three ExecuteIndirects and no PSO change, no
                        // rebinding and no second buffer.
                        //
                        // The whole LOD is ONE group whenever nothing is fading,
                        // which is the overwhelmingly common case: the two
                        // trailing counts are zero and the loop issues one call,
                        // exactly as it did before the fade existed.
                        //
                        // ⚠️ EACH GROUP NOW CARRIES ITS OWN PIPELINE, and the
                        // three are not interchangeable. SOLID gets a pixel
                        // shader with no discard in it, so early-Z is back for
                        // the case that is essentially the whole frame and no
                        // stale push constant can clip it. FADING IN gets a
                        // depth bias, because it is the COARSER cascade of the
                        // pair and the two surfaces are near-coplanar wherever
                        // the ground is flat -- without it, which of them wins
                        // the depth test flips as the camera moves a fraction
                        // of a pixel, and the dither pattern crawls. See
                        // RenderStateDesc::OpaqueDepthBiased for what that is
                        // and is not a fix for.
                        const compute::render::MeshLodBlend blend = voxelManager->meshLodBlend(lod);

                        // ══════════════════ RULE 5: THE SOLID GROUP SPLITS IN THREE ══════════════════
                        //
                        // ...and ONLY when the debug view is on. The solid run
                        // is already ordered [PROCEDURAL | LAYER | FALLBACK] by
                        // VoxelMeshCache::finishLists(), so the split costs two
                        // extra ExecuteIndirects over the same buffer with the
                        // same PSO and the same state -- and with the view off
                        // it is the single call it has always been, byte for
                        // byte. That is what makes the diagnosis free in the
                        // shipping path rather than merely cheap.
                        //
                        // ⚠️ THE FADE GROUPS ARE NOT SPLIT AND MUST NOT BE. Both
                        // halves of a fade have to carry the SAME extraData or
                        // the two would tint differently on complementary halves
                        // of one dither pattern, which reads as noise rather
                        // than as a fade. They are labelled by their cascade
                        // alone, with the class left at procedural.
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
                            // Reinterpreted by the shader's asfloat(). memcpy
                            // rather than a cast because the two are different
                            // types of the same width, and this is the spelling
                            // that is not undefined.
                            std::memcpy(&meshConstants.chunkId,    &group.boundary,  sizeof(float));
                            std::memcpy(&meshConstants.materialId, &blend.halfWidth, sizeof(float));
                            meshConstants.extraData = packVoxelMeshDebug(
                                static_cast<VoxelMeshDebugMode>(debugMode), lod, group.drawClass);
                            cmdList.pushGraphicsConstants(meshConstants);

                            cmdList.executeIndirect(cmdSigDrawInstanced.Get(), group.count, cmdBuf,
                                                    (UINT64)group.first * sizeof(D3D12_DRAW_ARGUMENTS));
                        }

                    } else if (drawSmoothMesh) {
                        // THE PER-FRAME POOL. Reached only while the cache has
                        // nothing for this frame -- a cold bake, or the A/B
                        // toggle turned off. VoxelRenderManager decides that,
                        // once, and skips the extraction that fills these
                        // buffers whenever the branch above is the live one, so
                        // the two are never both drawn.

                        // The SOLID pipeline, and that is now structural rather
                        // than a convention. This path never fades -- it is the
                        // per-frame re-mesh, which has exactly one cascade per
                        // chunk -- and it used to share PSMainMesh with the
                        // cached one, reading whatever b0 the tile stage had
                        // left behind. The comment below explains why that was
                        // harmless; a pipeline with no discard in it is why it
                        // no longer has to be.
                        cmdList.setPipelineState(wireframe ? shellMeshSolidWireframePSO.Get()
                                                           : shellMeshSolidPSO.Get());

                        // Prepare the Vertex Buffer View
                        D3D12_VERTEX_BUFFER_VIEW vbView = {};
                        vbView.BufferLocation = voxelManager->getSmoothMeshVB(lod);
                        vbView.StrideInBytes = sizeof(vertex); // 60 bytes
                        vbView.SizeInBytes = voxelManager->getSmoothMeshVertexCount(lod) * sizeof(vertex);

                        // Prepare the Index Buffer View
                        D3D12_INDEX_BUFFER_VIEW ibView = {};
                        ibView.BufferLocation = voxelManager->getSmoothMeshIB(lod);
                        ibView.Format = DXGI_FORMAT_R32_UINT; // u32 index format assumed
                        ibView.SizeInBytes = voxelManager->getSmoothMeshIndexCount(lod) * sizeof(uint32_t);

                        cmdList.getGraphicsCommandList()->IASetVertexBuffers(0, 1, &vbView);
                        cmdList.getGraphicsCommandList()->IASetIndexBuffer(&ibView);

                        // SOLID, explicitly. This path shares PSMainMesh with
                        // the cached one, so it reads the same b0 fields -- and
                        // b0 is whatever the last stage pushed, which is the
                        // tile stage's SRV index in vbIdx. It happens to be
                        // harmless today because that stage leaves materialId at
                        // zero and a zero half-width disables the clip, but
                        // "harmless because of a field somebody else did not
                        // set" is not a property to leave standing in a shader
                        // that discards.
                        PushConstants smoothConstants = {};
                        cmdList.pushGraphicsConstants(smoothConstants);

                        // Draw
                        cmdList.getGraphicsCommandList()->DrawIndexedInstanced(voxelManager->getSmoothMeshIndexCount(lod), 1, 0, 0, 0);

                    } else if (cachedCubes) {
                        // CACHED CUBES: one command per chunk, out of one pool.
                        //
                        // The push constants set vbIdx (the pool's SRV) for the
                        // whole batch; the command signature then overwrites
                        // only chunkId per command, so each chunk reaches its
                        // own block. Setting them here and not per chunk is the
                        // point of the signature -- otherwise this would be a
                        // CPU loop of DrawInstanced calls again.
                        const uint32_t cmdCount = voxelManager->getShellChunkCommandCount(lod);
                        if (cmdCount == 0) continue;

                        cmdList.setPipelineState(wireframe ? shellWireframePSO.Get() : shellPSO.Get());
                        cmdList.getGraphicsCommandList()->IASetIndexBuffer(nullptr);

                        PushConstants constants = {};
                        constants.vbIdx = voxelManager->getShellPoolSrvIndex();
                        constants.chunkId = 0;   // overwritten per command
                        constants.extraData = 0;
                        cmdList.pushGraphicsConstants(constants);

                        gpuResource* cmdBuf = rgCtx.getResource(data.shellChunkCmds[lod]);
                        cmdList.executeIndirect(cmdSigShellChunk.Get(), cmdCount, cmdBuf, 0);
                    }
                    // No further branch. Cubes come from the cache or not at all
                    // -- the per-frame extraction that used to fill a shared
                    // instance buffer is gone, so there is nothing else to draw
                    // them from. The mesh still has two sources, and the order
                    // above is the priority: cache first, per-frame pool only
                    // when the cache has nothing.
                }
            }
        );
    }

    void IndirectVoxelPass::destroy() {
        shellPSO.Reset();
        shellMeshPSO.Reset(); // Don't forget to clean up
        tilePSO.Reset();
        shellWireframePSO.Reset();
        shellMeshWireframePSO.Reset();
        tileWireframePSO.Reset();
        shellMeshSolidPSO.Reset();
        shellMeshSolidWireframePSO.Reset();
        shellMeshCoarseFadePSO.Reset();
        shellMeshCoarseFadeWireframePSO.Reset();
        cmdSigDrawInstanced.Reset();
        cmdSigShellChunk.Reset();
        cmdSigDrawIndexedInstanced.Reset();
        LOG_INFO("IndirectVoxelPass destroyed.");
    }
}