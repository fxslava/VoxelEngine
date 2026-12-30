#include "renderer/passes/standardPasses.h"
#include "material/materialPass.h"
#ifdef VOXEL_DX12_ONLY
#include "renderer/passes/grassPass.h"
#include "renderer/passes/fieldPass.h"

core::fields::Residency core::fields::residency(Id id) {
    const auto& counters=renderer::FieldPass::diagnostics;
    const auto it=counters.find(id);
    return it==counters.end() ? Residency{} : it->second;
}
#endif
#include "renderer/terrainLighting.h"
#include "core/debugVariable.h"
#include "core/graphicsOptions.h"
#include "renderer/vertex.h"
#include "core/renderContracts.h"
#include <imgui.h>
#include "imgui_impl_dx12.h"
#include "rhi/dxHelper.h"
#include "rhi/pipeline/shaderReflector.h"
#include <scene/transform.h>
#include "core/atmosphere.h"
#include "renderer/cinematicEffects.h"
#include "renderer/exposureMeter.h"
#include "renderer/solarMeter.h"
#include "renderer/motionBlur.h"
#include "renderer/astronomicalSky.h"

static core::DebugVariable g_viewMode("r_viewMode",
    core::EnumData{ 4, { "Albedo", "Normals", "Emissive / AO", "Depth (WIP)", "Final Lighting", "Velocity" } },
    "Select render target to display"
);

core::DebugVariable g_taaEnabled("r_taa", true, "Enable Temporal Anti-Aliasing");

namespace renderer {
    static bool cinematic(const RenderContext& ctx) {
        return !wave6::settings.isolated() && !isGBufferDebugMode(ctx.viewMode) && gLightingSettings.enabled &&
               gLightingSettings.view==0 && g_viewMode.asEnum()==4 &&
               (!wave6::settings.enabled || wave6::settings.view==0);
    }
    static bool bloomActive(const RenderContext& ctx) {
        const auto& c=gLightingSettings.cine;
        return cinematic(ctx) && (c.diagnostic==7 || (c.bloom && (!c.diagnostic || c.diagnostic==8)));
    }
    static bool meterActive(const RenderContext& ctx) {
        const auto& c=gLightingSettings.cine;
        return cinematic(ctx) && (c.diagnostic==8 || (!c.diagnostic && (c.autoExposure || gCameraLight.mode==3)));
    }
    static bool taaRunsThisFrame(const RenderContext& ctx) {
        return g_taaEnabled.asBool() && cinematic(ctx) && !gLightingSettings.cine.diagnostic;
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

#ifdef VOXEL_DX12_ONLY
    bool VegetationPipeline::hdr(const RenderContext& ctx) const {
        return grass && grass->hdr() && gLightingSettings.enabled &&
               !wave6::settings.isolated() && !isGBufferDebugMode(ctx.viewMode) &&
               core::masks::view().options.mode==core::masks::Mode::Off;
    }
    bool VegetationPipeline::add(renderGraph& graph,const RenderContext& ctx,TerrainMaterialView terrain,bool full) {
        if(wave6::settings.isolated() && !(grass->voxel() && wave6::settings.view==0)) return false;
        auto view=core::masks::view();
        masks->add(graph,ctx,view,grass->needsMask(),full);
        colormap->add(graph,ctx,view,grass->needsColor(),full);
        return grass->add(graph,ctx,view,masks->channelZero(),terrain,colormap->channelZero(),
                          full,full && g_taaEnabled.asBool(),full && taaRunsThisFrame(ctx));
    }
#endif

    void LightingPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;
        std::wstring path = core::getAssetFullPath(L"shaders/lighting.hlsl");

        std::vector<rhi::ShaderMacro> defines;
        if(probeLookup(device->integratedProfile())) defines.push_back({L"PROBE_LOOKUP",L"1"});
        if(core::renderingOption("ISOLITH_W6_FILTER", device->integratedProfile()))
            defines.push_back({L"W6_FILTER",L"1"});
        // Keep the large material projection loops out of scenes that do
        // not bind the optional sidecar. Both variants shade visible leaves.
        auto createLighting=[&](const char* name) {
            return pManager->getGraphicsPSO(name,
                {path,L"VSMain",L"vs_6_2",{}},{path,L"PSMain",L"ps_6_2",defines},
                {},{DXGI_FORMAT_R16G16B16A16_FLOAT},DXGI_FORMAT_UNKNOWN,rhi::RenderStateDesc::NoDepth());
        };
#ifdef VOXEL_DX12_ONLY
        terrainCoveragePSO=createLighting("LightingTerrainCoverage");
        defines.push_back({L"CACHED_COVERAGE",L"1"});
        cachedCoveragePSO=createLighting("LightingCachedCoverage");
        defines.push_back({L"VISTA",L"1"});
        vistaPSO=createLighting("VistaLighting");
        defines.push_back({L"VISTA_FIELDS",L"1"});
        vistaFieldsPSO=createLighting("VistaFieldLighting");
        defines.pop_back();
        defines.pop_back();
        defines.pop_back();
#endif
        defines.push_back({L"WITHOUT_COVERAGE",L"1"});
        pso=createLighting("LightingPSO");

        effects=std::make_shared<CinematicEffects>();
        effects->initialize(globalRS,pManager);
        meter=std::make_shared<ExposureMeter>();
        meter->initialize(globalRS,pManager);
        solar=std::make_shared<SolarMeter>();
        solar->initialize(globalRS,pManager);
        motionBlur=std::make_shared<MotionBlur>();
        motionBlur->initialize(globalRS,pManager);
        registry=device->getRegistry();
        for(UINT i=0;i<device->getSettings().frameCount;++i)
            pointLightsByFrame.push_back(registry->allocate());
        terrain=std::make_shared<MaterialPass>(device,globalRS,pManager);
        astronomy=std::make_shared<AstronomicalSky>(globalRS,pManager);
#ifdef VOXEL_DX12_ONLY
        // Allocation remains lazy. Keep both sets of descriptors valid across
        // scene changes and the editor's geology/latent material toggle.
        if(core::graphicsOption("ISOLITH_GEO_GPU",1,0,1) && !traceTerrainOwners())
            geologyStream=std::make_shared<MaterialPass>(device,globalRS,pManager,true);
#endif
    }

    bool LightingPass::isEnabled(const RenderContext& ctx) const {
        return !isGBufferDebugMode(ctx.viewMode);
    }

    void LightingPass::addToGraph(renderGraph& graph, const RenderContext& ctx) {
        auto selected=geologyStream && wave6::settings.geology ? geologyStream : terrain;
        selected->schedule(graph,ctx,materialVista);
#ifdef VOXEL_DX12_ONLY
        *terrainView=selected->materialView();
#endif
        const auto& settings=gLightingSettings.cine;
        bool ao=cinematic(ctx) && (settings.ao || settings.diagnostic==4) && effects->ao(graph,ctx);
        bool readEye=meterActive(ctx) && meter->historyValid(ctx);
        const float shutter=motionBlur->prepare(ctx,cinematic(ctx) && !settings.diagnostic && !gShadowReview.view);
        bool foliage=false;
#ifdef VOXEL_DX12_ONLY
        if(vegetation && vegetation->hdr(ctx)) foliage=vegetation->add(graph,ctx,*terrainView,true);
#endif
        struct LightGraphData {
            rgResourceHandle foliageColor, foliageNormals;
            rgResourceHandle albedo;
            rgResourceHandle normal;
            rgResourceHandle emissive;
            rgResourceHandle worldPos;
            rgResourceHandle velocity;
            rgResourceHandle finalColor, aoMap, previousEye;
        };

        graph.addPass<LightGraphData>("Lighting_Pass",
            [&](rgBuilder& builder, LightGraphData& data) {
                data.albedo = builder.getTexture("GBuffer_Albedo");
                data.normal = builder.getTexture("GBuffer_Normal");
                data.emissive = builder.getTexture("GBuffer_Emissive");
                data.worldPos = builder.getTexture("GBuffer_WorldPos");
                data.velocity = builder.getTexture("GBuffer_Velocity");
                if(foliage) {
                    data.foliageColor=builder.getTexture("Foliage_Albedo");
                    data.foliageNormals=builder.getTexture("Foliage_Normal");
                    builder.read(data.foliageColor);
                    builder.read(data.foliageNormals);
                }

                textureDesc finalDesc = textureDesc::renderTarget(ctx.renderWidth, ctx.renderHeight, DXGI_FORMAT_R16G16B16A16_FLOAT, 0,0,0,1);
                data.finalColor = builder.createTexture(shutter>0 ? "MotionSource" : "SceneColor", finalDesc);

                if(ao) {
                    data.aoMap=builder.getTexture("CineAO");
                    builder.read(data.aoMap);
                }
                if(readEye) {
                    data.previousEye=builder.createPersistentTexture(meterName(ctx.absoluteFrameCount^1),eyeDesc());
                    builder.read(data.previousEye);
                }
                builder.read(data.albedo);
                builder.read(data.normal);
                builder.read(data.emissive);
                builder.read(data.worldPos);
                builder.read(data.velocity);

                builder.writeRenderTarget(data.finalColor);
            },
            [this, ctx, ao, readEye, selected, foliage](const LightGraphData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                cmdList.getGraphicsCommandList()->SetGraphicsRootSignature(globalRootSignature);
                cmdList.bindGraphicsBindlessHeaps(ctx.device->getRegistry()->getHeap());

                D3D12_VIEWPORT renderVP = { 0.0f, 0.0f, (float)ctx.renderWidth, (float)ctx.renderHeight, 0.0f, 1.0f };
                D3D12_RECT renderRect = { 0, 0, (LONG)ctx.renderWidth, (LONG)ctx.renderHeight };
                cmdList.getGraphicsCommandList()->RSSetViewports(1, &renderVP);
                cmdList.getGraphicsCommandList()->RSSetScissorRects(1, &renderRect);

                cmdList.setPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                cmdList.setPipelineState(pso.Get());

                // Do not rewrite an in-flight descriptor on a different allocator slot.
                auto pointLightsSrv=pointLightsByFrame[ctx.frameIndex];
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
                auto& v=lightData.cine;
                static const bool receiverPlane=core::graphicsOption(
                    "ISOLITH_SHADOW_PLANE",ctx.device->integratedProfile(),0,1)!=0;
                v[23]={float(gShadowReview.view),float(gShadowReview.cascade),float(receiverPlane),0};
                if (ctx.absoluteFrameCount==0) LOG_INFO("[CSM] receiver plane={}",receiverPlane);
                using namespace DirectX;
                XMStoreFloat4(&v[0],invView.r[2]);
                XMStoreFloat4(&v[1],invView.r[0]/XMVectorGetX(ctx.projMatrix.r[0]));
                XMStoreFloat4(&v[2],invView.r[1]/XMVectorGetY(ctx.projMatrix.r[1]));
                const auto& c=gLightingSettings.cine;
                if(cinematic(ctx)) {
                    static const auto epoch=std::chrono::steady_clock::now();
                    float seconds=std::chrono::duration<float>(std::chrono::steady_clock::now()-epoch).count();
                    if(std::getenv("ISOLITH_FIXED_REPLAY")) seconds=float(ctx.absoluteFrameCount)/60.f;
                    v[3]={float(c.diagnostic),seconds,float(taaRunsThisFrame(ctx)),float(ctx.absoluteFrameCount%4096)};
                    v[20]={ao?float(rgCtx.getSrvIndex(data.aoMap)):-1.f,
                           float(c.atmosphere||c.heightFog||c.mist||c.localFog||c.volumetric||c.diagnostic==5||c.diagnostic==6),
                           readEye?float(rgCtx.getSrvIndex(data.previousEye)):-1.f,float(gCameraLight.mode)};
                    if(gCameraLight.mode) {
                        LightingSettings bulb;
                        bulb.temperature=gCameraLight.temperature;
                        const auto rgb=bulb.sunRGB();
                        v[21]={rgb[0],rgb[1],rgb[2],gCameraLight.intensity};
                        v[22]={gCameraLight.radius,gCameraLight.attenuation,
                            std::cos(XMConvertToRadians(gCameraLight.innerAngle)),
                            std::cos(XMConvertToRadians(gCameraLight.outerAngle))};
                    }
                } else v[20]={-1,0,-1,0};
                if(gLightingSettings.enabled && !wave6::settings.isolated()) prepareAtmosphere(gLightingSettings,lightData.cameraPos.y,v[3].y,
                    v,lightData.lightColor,lightData.sky);

                lightData.albedoTexIdx = rgCtx.getSrvIndex(data.albedo);
                lightData.normalTexIdx = rgCtx.getSrvIndex(data.normal);
                lightData.emissiveAoTexIdx = rgCtx.getSrvIndex(data.emissive);
                lightData.worldPosTexIdx = rgCtx.getSrvIndex(data.worldPos);
                lightData.velocityTexIdx = rgCtx.getSrvIndex(data.velocity);
                lightData.viewMode = g_viewMode.asEnum();

                lightData.pointLightsBufferIdx = pointLightsSrv.index;
                lightData.pointLightCount = static_cast<uint32_t>(pointLights.size());

                selected->bind(lightData,ctx.frameIndex);
                lighting->integrate(ctx,cmdList,lightData);
                // The fullscreen pass has no vertex buffer. Use its four root
                // constants for the two leaf descriptors, transmission and flags.
                PushConstants leaves{};
#ifdef VOXEL_DX12_ONLY
                if(foliage) {
                    static const auto transmission=core::graphicsOption("ISOLITH_GRASS_TRANSMISSION",101,0,100);
                    static const auto gather=core::graphicsOption("ISOLITH_GRASS_LIGHT_QUALITY",2,0,1);
                    const float t=transmission>100 ? ctx.grass.transmission : .01f*transmission;
                    const bool indirect=gather>1 ? ctx.grass.gatherProbes : gather!=0;
                    leaves.vbIdx=rgCtx.getSrvIndex(data.foliageColor);
                    leaves.chunkId=rgCtx.getSrvIndex(data.foliageNormals);
                    std::memcpy(&leaves.materialId,&t,sizeof(t));
                    leaves.extraData=indirect ? 3u : 1u;
                    auto jitter=g_taaEnabled.asBool() ? terrainJitter(ctx.absoluteFrameCount,ctx.renderWidth,ctx.renderHeight)
                                                     : DirectX::XMFLOAT2{0,0};
                    v[0].w=jitter.x;
                    v[1].w=jitter.y;
                }
#endif
                if(cinematic(ctx)) astronomy->record(ctx,cmdList,lightData);
                rhi::GraphicsDetail composition(cmdList.getGraphicsCommandList(),"Deferred composition");
                auto* pixel=pso.Get();
                if(lightData.vegViews.w && terrainCoveragePSO) {
                    // Projection inspection always requests the real filtered footprint.
                    pixel=lightData.vegTexture.w>=5 && lightData.vegViews.w!=9 && cachedCoveragePSO
                        ? cachedCoveragePSO.Get() : terrainCoveragePSO.Get();
                    if(lightData.vegControls.w!=0 && (lightData.vegViews.w<=2 || lightData.vegViews.w>=10) && vistaPSO && vistaFieldsPSO)
                        pixel=lightData.vegControls.w>0 ? vistaPSO.Get() : vistaFieldsPSO.Get();
                }
                cmdList.setPipelineState(pixel);
                ctx.bindLightingData(cmdList, lightData);
                cmdList.pushGraphicsConstants(leaves);
				cmdList.drawInstanced(3, 1, 0, 0);
                composition.finish();
                lighting->end(ctx,cmdList);
            }
        );
        if(shutter>0) motionBlur->schedule(graph,ctx,foliage,shutter);
        // Sample before grid, brush, guides and the editor overlay enter the graph.
        if(auto disk=projectSolarDisk(ctx,cinematic(ctx))) solar->schedule(graph,ctx,disk,foliage);
        if(meterActive(ctx)) meter->schedule(graph,ctx);
        if(bloomActive(ctx)) effects->bloom(graph,ctx,"SceneColor");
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
        const auto& s=gLightingSettings;
        const auto& c=s.cine;
        const auto& old=previous.cine;
        const bool shutter=core::motion.enabled && core::motion.angle>0;
        const bool cut=shutter ? MotionBlur::shutterCut(ctx) : cameraCut(ctx);
        bool reset=width!=ctx.renderWidth || height!=ctx.renderHeight || cut || shutter!=previousShutter ||
            lastFrame+1!=ctx.absoluteFrameCount || (lastSlot+1)%ctx.device->getSettings().frameCount!=ctx.frameIndex ||
            std::abs(previous.azimuth-s.azimuth)>3 || std::abs(previous.elevation-s.elevation)>3 ||
            std::abs(previous.sunIntensity-s.sunIntensity)>.5f || std::abs(previous.exposure-s.exposure)>.5f ||
            std::abs(previous.temperature-s.temperature)>500 || previous.shadows!=s.shadows || previous.gi!=s.gi ||
            old.ao!=c.ao || old.atmosphere!=c.atmosphere || old.mist!=c.mist || old.volumetric!=c.volumetric ||
            wave6::settings.geometry!=geometry || wave6::settings.scene!=scene ||
            old.heightFog!=c.heightFog || old.localFog!=c.localFog || previousLamp.mode!=gCameraLight.mode;
        scene=wave6::settings.scene;
        geometry=wave6::settings.geometry;
        previous=s;
        previousLamp=gCameraLight;
        previousShutter=shutter;
        width=ctx.renderWidth;
        height=ctx.renderHeight;
        lastFrame=ctx.absoluteFrameCount;
        lastSlot=ctx.frameIndex;
        struct TAAData {
            rgResourceHandle world;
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
                data.world=builder.getTexture("GBuffer_WorldPos");
                builder.readCompute(data.world);
                builder.readCompute(data.historyRead);
                builder.writeCompute(data.historyWrite);
            },
            [this, ctx, reset](const TAAData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
                cmdList.setPipelineState(pso.Get());
                cmdList.setComputeRootSignature(globalRootSignature);
                cmdList.bindComputeBindlessHeaps(ctx.device->getRegistry()->getHeap());

                using namespace DirectX;
                struct Reprojection {
                    XMFLOAT4X4 currentToPrevious;
                    XMFLOAT4 eye, previousEye;
                    uint32_t world, reset;
                } repro{};
                auto inv=XMMatrixInverse(nullptr,ctx.viewMatrix);
                XMStoreFloat4x4(&repro.currentToPrevious,XMMatrixInverse(nullptr,ctx.projMatrix)*inv*
                    ctx.prevViewMatrix*ctx.prevProjMatrix);
                XMStoreFloat4(&repro.eye,inv.r[3]);
                XMStoreFloat4(&repro.previousEye,XMMatrixInverse(nullptr,ctx.prevViewMatrix).r[3]);
                repro.world=rgCtx.getSrvIndex(data.world);
                repro.reset=reset;
                ctx.bindComputeVoxelWorldData(cmdList,repro);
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

    void OutputPass::initialize(graphicsDevice* device, ID3D12RootSignature* globalRS, rhi::PipelineManager* pManager) {
        globalRootSignature = globalRS;
#ifdef VOXEL_DX12_ONLY
        fields=std::make_shared<FieldPass>(device, globalRS, pManager);
        if(!vegetation) vegetation=std::make_shared<VegetationPipeline>();
        vegetation->grass=std::make_shared<GrassPass>(*pManager);
        vegetation->masks=std::make_shared<VoxelMaskPass>(device, globalRS, pManager);
        vegetation->colormap=std::make_shared<VoxelMaskPass>(device, globalRS, pManager,true);
#else
        (void)device;
#endif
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
        const auto disk=projectSolarDisk(ctx,cinematic(ctx));
        struct TonemapData { rgResourceHandle srcHDR, dstLDR, bloom, eye, solar; };

        graph.addPass<TonemapData>("Tonemap_Pass",
            [&](rgBuilder& builder, TonemapData& data) {
                std::string srcName = taaRunsThisFrame(ctx) ?
                    "TAA_History_" + std::to_string(ctx.frameIndex) :
                    "SceneColor";

                data.srcHDR = builder.getTexture(srcName);

                data.dstLDR = builder.importResource("BackBuffer", ctx.currentBackBuffer,
                                                     ctx.currentBackBuffer->getState());

                if(disk) {
                    data.solar=builder.getTexture(solarHistory(ctx.absoluteFrameCount));
                    builder.read(data.solar);
                }
                if(bloomActive(ctx)) {
                    data.bloom=builder.getTexture("CineBloom");
                    builder.read(data.bloom);
                }
                if(meterActive(ctx)) {
                    data.eye=builder.getTexture(meterName(ctx.absoluteFrameCount));
                    builder.read(data.eye);
                }
                builder.read(data.srcHDR);
                builder.writeRenderTarget(data.dstLDR);
            },
            [this, ctx, disk](const TonemapData& data, rgExecutionContext& rgCtx, d3d12CommandList& cmdList) {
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
                LightingData output{};
                const auto& c=gLightingSettings.cine;
                int diag=cinematic(ctx)?c.diagnostic:0;
                output.cine[0]={bloomActive(ctx)?float(rgCtx.getSrvIndex(data.bloom)):-1.f,
                                c.bloomStrength,float(c.thresholdFree),float(diag)};
                output.cine[1]={meterActive(ctx)?float(rgCtx.getSrvIndex(data.eye)):-1.f,
                                float(c.autoExposure),0,0};
                output.cine[2].x=wave6::settings.isolated()?0.f:float(gShadowReview.view);
                if(disk) {
                    output.cine[5]={disk.uv.x,disk.uv.y,float(ctx.displayWidth)/ctx.displayHeight,
                                    float(rgCtx.getSrvIndex(data.solar))};
                    output.cine[6]={c.flareIntensity*disk.feather,c.flareFalloff,c.flareGhosts,float(c.flareAperture)};
                    output.cine[7]={c.flareDispersion,c.flareStreak,c.flareLength,
                                    bloomActive(ctx)?1.f/(1.f+3.f*c.bloomStrength):1.f};
                }
                if(c.nightGrade && cinematic(ctx) && !diag && !gShadowReview.view) {
                    const float amount=c.nightMix*gLightingSettings.nightWeight();
                    auto tint=[](const std::array<float,3>& rgb) {
                        const float y=.2126f*rgb[0]+.7152f*rgb[1]+.0722f*rgb[2];
                        if(y<.001f) return DirectX::XMFLOAT4{1,1,1,0};
                        return DirectX::XMFLOAT4{rgb[0]/y,rgb[1]/y,rgb[2]/y,0};
                    };
                    output.cine[8]={amount,c.nightSaturation,(c.nightContrast-1)*amount,std::exp2(c.nightEV*amount)};
                    output.cine[9]=tint(c.nightShadows);
                    output.cine[10]=tint(c.nightMidtones);
                    const auto& e=gLightingSettings.environment;
                    const auto& m=e.moonColor;
                    const float sum=m[0]+m[1]+m[2];
                    if(e.enabled && (e.moonLighting || e.moonVisible) && e.moonIntensity>0 && sum>.001f)
                        output.cine[11]={m[0]/sum,m[1]/sum,m[2]/sum,1};
                }
                ctx.bindLightingData(cmdList,output);
                float gain = wave6::settings.isolated() ? 1.f : std::exp2(gLightingSettings.exposure);
                std::memcpy(&constants.chunkId,&gain,sizeof(gain));
                constants.materialId = wave6::settings.isolated() ? 0 : gLightingSettings.toneMap;
                cmdList.pushGraphicsConstants(constants);

                cmdList.drawInstanced(3, 1, 0, 0);
            }
        );

#ifdef VOXEL_DX12_ONLY
        if(!vegetation->hdr(ctx)) {
            const bool lit=terrainView && !isGBufferDebugMode(ctx.viewMode);
            vegetation->add(graph,ctx,lit ? *terrainView : TerrainMaterialView{},false);
        }
        fields->add(graph,ctx);
#endif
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
