#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>

namespace compute::svo {
    class TerrainStore;
    // Coordinates in units of *this* cascade. Never a LOD0 fallback pointer.
    struct VoxelChunkKey {
        uint32_t lod = 0;
        int32_t x = 0, y = 0, z = 0;

        bool operator==(const VoxelChunkKey& k) const {
            return lod == k.lod && x == k.x && y == k.y && z == k.z;
        }
    };

    struct VoxelEditGrid {
        uint32_t x = 0, y = 0, z = 0;
        float originX = 0, originY = 0, originZ = 0, pitch = 0;
    };

    enum class VoxelRead { Ready, Missing, Pending, Failed };

    struct VoxelEdit {
        VoxelChunkKey key;
        const void* data;
        uint64_t expectedRevision;
    };

    struct VoxelProviderStats {
        size_t allocatedBytes = 0; // staging capacity including the worker's transfer page
        size_t residentChunks = 0, dirtyChunks = 0, indexedChunks = 0;
        size_t queueDepth = 0, peakQueueDepth = 0;
        uint64_t commits = 0, evictions = 0, backpressure = 0, conflicts = 0;
        uint64_t readBytes = 0, writtenBytes = 0, writeMicros = 0;
        uint64_t staleCompletions = 0, ioErrors = 0;
        uint64_t journalBytes = 0, compactions = 0, compactionErrors = 0;
    };

    // The edit layer overrides procedural/baked composition, independently at every LOD.
    // No render handles, CUDA types, GPU fences or page table references cross this API.
    class VoxelDataProvider {
    public:
        static constexpr size_t pageBytes = 32 * 32 * 32;

        VoxelDataProvider();
        ~VoxelDataProvider();
        VoxelDataProvider(const VoxelDataProvider&) = delete;
        VoxelDataProvider& operator=(const VoxelDataProvider&) = delete;

        // Lifecycle barriers for the scene owner. On I/O failure close() retains dirty RAM
        // and returns false. Resolve the error and retry before destroying the provider.
        bool open(const std::filesystem::path& directory, size_t ramChunks = 256,
                  size_t queueDepth = 64, size_t maxKeys = 1024 * 1024,
                  const std::filesystem::path& terrainBase = {});
        bool openSnapshot(const std::filesystem::path& sourceDirectory,
                          const std::filesystem::path& freshDirectory, size_t ramChunks = 256,
                          size_t queueDepth = 64, size_t maxKeys = 1024 * 1024,
                          const std::filesystem::path& terrainBase = {});
        // Call before authoring. A legacy journal adopts its scene coordinates once.
        // Changes to a populated tagged grid require explicit resampling elsewhere.
        bool bindGrid(const VoxelEditGrid& grid);
        bool flush();
        bool saveTo(const std::filesystem::path& directory, uint64_t expectedRevision = UINT64_MAX);
        void markSaved(uint64_t revision);
        bool hasUnsavedChanges() const;
        bool compact();

        // A failed destructor fallback retains dirty RAM in a recovery queue.
        // Retry on a writable volume before process exit.
        static size_t pendingRecoveries();
        static size_t retryRecoveries(const std::filesystem::path& directory);
        bool close();

        // Copy into caller-owned storage. Pending and Failed must never fall back to
        // procedural regeneration. Only Missing lets the caller compose a fresh base.
        VoxelRead read(VoxelChunkKey key, void* dst, uint64_t* outRevision = nullptr);
        uint64_t revision(VoxelChunkKey key) const;
        uint64_t generation() const;
        bool contains(VoxelChunkKey key) const { return revision(key) != 0; }

        // All nonblocking. Refusal leaves ownership with the caller. A batch publishes
        // the child and its filtered ancestors together or leaves every version alone.
        bool commit(VoxelChunkKey key, const void* bytes);
        bool commitIfRevision(VoxelChunkKey key, const void* bytes, uint64_t expectedRevision);
        bool commitBatch(const VoxelEdit* edits, size_t count, uint64_t* outRevision = nullptr);

        // Only for background authoring jobs. Never wait on a render thread.
        bool commitBlocking(VoxelChunkKey key, const void* bytes);
        VoxelRead readBlocking(VoxelChunkKey key, void* dst, uint64_t* outRevision = nullptr);

        VoxelProviderStats stats() const;
        TerrainStore& terrain() { return *atlas; }
        const TerrainStore& terrain() const { return *atlas; }
        uint64_t contentGeneration() const;
        void markTerrainSaved(uint64_t revision);
        static void filterChild(VoxelChunkKey child, const void* childData, void* parentData);

    private:
        struct Impl;
        std::unique_ptr<Impl> m;
        std::unique_ptr<TerrainStore> atlas;
        uint64_t savedTerrain = 0;
    };
}
