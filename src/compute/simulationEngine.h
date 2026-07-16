#pragma once
#include "compute/cudaManager.h"
#include "compute/graph/simGraph.h"
#include "scene/simComponents.h"
#include <entt/entt.hpp>
#include <vector>
#include <memory>
#include <string>

// Forward declarations — keeps the compute layer free of DX12/SVO headers
namespace rhi                { class graphicsDevice; }
namespace renderer           { class renderTargetManager; }
namespace compute::svo       { class SvoManager; class Voxelizer; class MeshBuilder; struct SvoWorldConfig; }
namespace compute::render    { class VoxelRenderManager; }

namespace compute {

    // ── Particle Pool ──────────────────────────────────────────────────────────
    // Единый CUDA-аллокатор для всех систем частиц.
    // Выдаёт слайсы (ParticleSlice) из одного большого cuMemAlloc.
    // Свободные слоты отслеживаются GPU — CPU-side free list не нужен.
    class CudaParticlePool {
    private:
        CUdeviceptr m_pool     = 0;
        size_t      m_capacity = 0;  // байт
        size_t      m_head     = 0;  // bump pointer в байтах

        // Консервативный резерв CUB temp на слайс (~40–80 КБ для 10M частиц).
        static constexpr size_t CUB_TEMP_RESERVE = 1u << 20; // 1 МБ
        static constexpr size_t ALIGN            = 256;

        static size_t alignUp(size_t v) { return (v + ALIGN - 1) & ~(ALIGN - 1); }

    public:
        bool          initialize(CudaManager* cuda, uint32_t maxTotalParticles);
        ParticleSlice alloc(uint32_t count);
        void          free(ParticleSlice) { /* bump-аллокатор: рекламация отдельных слайсов не реализована */ }
        void          destroy();
    };

    // ── Simulation Engine ──────────────────────────────────────────────────────
    class SimulationEngine {
    private:
        // ── Sync Fence ────────────────────────────────────────────────────────
        CUexternalSemaphore m_sharedFence = nullptr;
        // Мост async → main stream: сигнал DX12-фенса не должен обгонять extraction.
        CUevent m_extractDoneEvent = nullptr;
        // Мост main → async stream: extraction читает воксельные пулы, которые
        // sim-графы (эрозия и т.д.) пишут на main stream в этом же кадре.
        CUevent m_simDoneEvent = nullptr;

        // ── Compute Context ───────────────────────────────────────────────────
        CudaManager* m_cuda = nullptr;

        // ── Particle Pool ─────────────────────────────────────────────────────
        CudaParticlePool m_particlePool;

        // ── Simulation Graphs ─────────────────────────────────────────────────
        std::vector<std::unique_ptr<SimGraph>> m_activeGraphs;
        std::vector<uint32_t>                  m_freeGraphIds;

        // ── SVO ───────────────────────────────────────────────────────────────
        std::unique_ptr<svo::SvoManager>            m_svoManager;
        std::unique_ptr<svo::Voxelizer>             m_voxelizer;
        std::unique_ptr<svo::MeshBuilder>           m_meshBuilder;
        std::unique_ptr<render::VoxelRenderManager> m_voxelRenderer;

    public:
        // ── Lifecycle ─────────────────────────────────────────────────────────

        // Инициализация частичного пула. Вызывается сразу после cuda.initialize().
        bool initialize(CudaManager* cudaManager, uint32_t maxTotalParticles = 10'000'000);

        // Инициализация SVO-хранилища (только CUDA).
        // Вызывается после initialize(), до renderer.initializePipelines().
        bool initializeSvo(const svo::SvoWorldConfig& config,
                           uint32_t maxPages  = 32768,
                           uint32_t maxChunks = 256 * 256 * 128);

        // Инициализация рендер-части SVO (CUDA + DX12 interop).
        // Вызывается после renderer.initializePipelines().
        bool initializeSvoRenderer(rhi::graphicsDevice*           device,
                                   renderer::renderTargetManager* rtManager,
                                   uint32_t maxTiles       = 256 * 256,
                                   uint32_t maxShellVoxels = 256 * 256);

        // Регистрация DX12 Fence. Вызывается один раз после поднятия рендерера.
        bool registerSyncFence(HANDLE fenceSharedHandle);

        void destroy();

        // ── Particle Graphs ───────────────────────────────────────────────────

        // Выделяет слайс из пула. Caller заполняет SimDataBundle и передаёт в createGraph.
        ParticleSlice allocParticleSlice(uint32_t count);
        uint32_t      createGraph(SimDataBundle bundle, const std::string& name = "UnnamedGraph");
        SimGraph*     getGraph(uint32_t id);
        void          destroyGraph(uint32_t id);

        // ── Per-frame ─────────────────────────────────────────────────────────

        // waitValue  — fence-значение, которое ждём от DX12 (рендер предыдущего кадра завершён).
        // signalValue — fence-значение, которое сигналим DX12 (симуляция завершена).
        void update(entt::registry& registry, float dt, uint64_t waitValue, uint64_t signalValue);

        // ── SVO Accessors ─────────────────────────────────────────────────────

        svo::SvoManager*            getSvoManager()    const { return m_svoManager.get(); }
        svo::Voxelizer*             getVoxelizer()     const { return m_voxelizer.get(); }
        svo::MeshBuilder*           getMeshBuilder()   const { return m_meshBuilder.get(); }
        render::VoxelRenderManager* getVoxelRenderer() const { return m_voxelRenderer.get(); }
    };

} // namespace compute
