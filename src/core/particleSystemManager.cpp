#include "particleSystemManager.h"

#include "compute/graph/nodes/ThermalErosionNode.h"
#include "core/logger.h"

namespace core {
    ParticleSystemManager::CudaParticleBase ParticleSystemManager::createCudaParticleBase(
        entt::registry& reg, uint32_t count, float size, const std::string& namePrefix)
    {
        CudaParticleBase base;
        base.entity = reg.create();
        std::string name = namePrefix + "_" + std::to_string(static_cast<uint32_t>(base.entity));

        renderer::bufferDesc rDesc = renderer::bufferDesc::structured(count, sizeof(compute::RenderParticle), true, true);
        rhi::gpuBuffer* renderBuf = ctx->renderer->getRtManager()->getPersistentBuffer(rDesc, name + "_Render");

        if (!renderBuf) {
            LOG_ERROR("[Particles] '{}' could not be allocated ({} particles, {:.1f} MiB); "
                      "the system is not created.",
                      name, count,
                      (double)count * sizeof(compute::RenderParticle) / (1024.0 * 1024.0));
            return base;
        }

        CUexternalMemory extMem = nullptr;
        CUdeviceptr cudaRenderPtr = ctx->cuda->importDx12Buffer(
            renderBuf->getSharedHandle(),
            static_cast<size_t>(count) * sizeof(compute::RenderParticle),
            &extMem
        );

        CUdeviceptr cudaRenderCount = 0;
        cuMemAlloc(&cudaRenderCount, sizeof(uint32_t));
        cuMemsetD32(cudaRenderCount, 0, 1);

        base.rp.renderBuffer       = cudaRenderPtr;
        base.rp.renderCount        = cudaRenderCount;
        base.rp.maxRenderParticles = count;
        base.rp.decimationFactor   = 1;

        compute::ParticleSlice slice = ctx->sim->allocParticleSlice(count);
        compute::SimDataBundle bundle{};
        bundle.particles = slice;

        base.graphId = ctx->sim->createGraph(bundle, name);
        base.graph = ctx->sim->getGraph(base.graphId);

        rhi::bindlessIndex srvIdx = ctx->device->getRegistry()->allocate();
        ctx->device->getRegistry()->createSrvBuffer(
            ctx->device->getNativeDevice(),
            renderBuf->getNative(),
            count,
            sizeof(compute::RenderParticle),
            srvIdx
        );

        CudaParticleRenderComponent renderComp{};
        renderComp.renderBuffer    = renderBuf;
        renderComp.cudaExtMem      = extMem;
        renderComp.cudaRenderBuf   = cudaRenderPtr;
        renderComp.cudaRenderCount = cudaRenderCount;
        renderComp.srvIndex        = srvIdx.index;
        renderComp.maxParticles    = count;
        renderComp.particleSize    = size;
        reg.emplace<CudaParticleRenderComponent>(base.entity, renderComp);

        scene::LagrangianSimulationComponent simComp{};
        simComp.graphId = base.graphId;
        simComp.data    = bundle;
        reg.emplace<scene::LagrangianSimulationComponent>(base.entity, simComp);

        return base;
    }

    entt::entity ParticleSystemManager::spawnBoxEmitter(entt::registry& reg, uint32_t count,
                                 DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max, float size) {
        auto entity = reg.create();
        std::string bufferName = "ParticleSystem_" + std::to_string(static_cast<uint32_t>(entity));

        renderer::bufferDesc pDesc = renderer::bufferDesc::structured(count, sizeof(ParticleGPU));
        pDesc.isUAV = true;

        rhi::gpuBuffer* pBuffer = ctx->renderer->getRtManager()->getPersistentBuffer(pDesc, bufferName);

        if (!pBuffer) {
            LOG_ERROR("[Particles] '{}' could not be allocated ({} particles); the emitter is "
                      "not created.", bufferName, count);
            return entity;
        }

        rhi::bindlessIndex srvIdx = ctx->device->getRegistry()->allocate();
        ctx->device->getRegistry()->createSrvBuffer(
            ctx->device->getNativeDevice(), pBuffer->getNative(), count, sizeof(ParticleGPU), srvIdx
        );

        ParticleRenderComponent render{};
        render.renderBuffer = pBuffer;
        render.srvIndex = srvIdx.index;
        render.maxParticles = count;
        render.particleSize = size;
        reg.emplace<ParticleRenderComponent>(entity, render);

        CPUBoxEmitterComponent cpu{};
        cpu.boxMin = min; cpu.boxMax = max; cpu.needsUpdate = true;
        reg.emplace<CPUBoxEmitterComponent>(entity, cpu);

        return entity;
    }

    entt::entity ParticleSystemManager::spawnCudaEmitter(entt::registry& reg, uint32_t count,
                                  DirectX::XMFLOAT3 min, DirectX::XMFLOAT3 max, float size,
                                  CUtexObject heightmapCudaTex,
                                  DirectX::XMFLOAT3 terrainMin, DirectX::XMFLOAT3 terrainMax, float terrainScale)
    {
        auto base = createCudaParticleBase(reg, count, size, "CudaRainSystem");

        auto* kinNode       = base.graph->addNode<compute::KinematicsNode>();
        auto* collisionNode = base.graph->addNode<compute::CollisionNode>();
        auto* compactNode   = base.graph->addNode<compute::CompactionNode>();
        auto* emitNode      = base.graph->addNode<compute::EmitterNode>();
        auto* extractNode   = base.graph->addNode<compute::ExtractionNode>();

        if (heightmapCudaTex) { collisionNode->setHeightmap(heightmapCudaTex); }
        collisionNode->setTerrainParams(terrainMin, terrainMax, terrainScale);

        emitNode->setBounds({min.x, min.y, min.z}, {max.x, max.y, max.z});
        extractNode->setRenderPayload(base.rp);

        base.graph->addDependency(kinNode,       collisionNode);
        base.graph->addDependency(collisionNode, compactNode);
        base.graph->addDependency(compactNode,   emitNode);
        base.graph->addDependency(compactNode,   extractNode);

        return base.entity;
    }

    entt::entity ParticleSystemManager::spawnErosionSystem(entt::registry& reg, uint32_t count,
                                     CUtexObject heightmapTex,
                                     CUsurfObject heightmapSurf,
                                     uint32_t mapWidth, uint32_t mapHeight,
                                     DirectX::XMFLOAT3 terrainMin, DirectX::XMFLOAT3 terrainMax,
                                     float size)
    {
        auto base = createCudaParticleBase(reg, count, size, "ErosionSystem");

        auto* erosionNode = base.graph->addNode<compute::ErosionNode>();

        auto* compactNode = base.graph->addNode<compute::CompactionNode>();
        auto* emitNode    = base.graph->addNode<compute::ErosionEmitterNode>();
        auto* extractNode = base.graph->addNode<compute::ExtractionNode>();

        erosionNode->setSurface(heightmapTex, heightmapSurf, mapWidth, mapHeight);
        erosionNode->setTerrainParams(terrainMin, terrainMax);

        emitNode->setHeightmap(heightmapTex);
        emitNode->setSpawnArea(terrainMin, terrainMax);

        extractNode->setRenderPayload(base.rp);

        base.graph->addDependency(erosionNode, compactNode);
        base.graph->addDependency(compactNode, emitNode);
        base.graph->addDependency(compactNode, extractNode);

        return base.entity;
    }

    void ParticleSystemManager::update(entt::registry& reg) {
        auto view = reg.view<ParticleRenderComponent, CPUBoxEmitterComponent>();

        bool needUploadWait = false;
        for (auto entity : view) {
            auto& render = view.get<ParticleRenderComponent>(entity);
            auto& cpuSim = view.get<CPUBoxEmitterComponent>(entity);

            if (cpuSim.needsUpdate) {
                std::vector<ParticleGPU> cpuData(render.maxParticles);

                std::mt19937 rng(static_cast<uint32_t>(entity));
                std::uniform_real_distribution<float> distX(cpuSim.boxMin.x, cpuSim.boxMax.x);
                std::uniform_real_distribution<float> distY(cpuSim.boxMin.y, cpuSim.boxMax.y);
                std::uniform_real_distribution<float> distZ(cpuSim.boxMin.z, cpuSim.boxMax.z);

                for (uint32_t i = 0; i < render.maxParticles; ++i) {
                    cpuData[i].position = { distX(rng), distY(rng), distZ(rng) };
                    cpuData[i].life = 1.0f;
                }

                ctx->renderer->getStager()->uploadBuffer(
                    render.renderBuffer,
                    cpuData.data(),
                    cpuData.size() * sizeof(ParticleGPU)
                );

                cpuSim.needsUpdate = false;
                needUploadWait = true;
            }
        }

        if (needUploadWait) {
            ctx->renderer->getStager()->submitAndWait();
        }
    }
}
