/**
 * @file engineConfig.h
 * @brief Settings that belong to the INSTALLATION rather than to the scene.
 *
 * WHY THIS IS NOT IN THE .scene FILE
 *
 * `GlobalVoxelSettings` already carries a mesh-cache number, and it is a
 * different kind of number. The scene's `meshCacheBudgetMB` is a QUALITY policy:
 * how much geometry this world is meant to keep standing by, authored once and
 * shipped with the world so it looks the same on every machine. What lives here
 * is a HARDWARE policy: how much VRAM the pool on THIS card may occupy. A scene
 * authored on a 24 GB card must not come up asking a 6 GB card for the same
 * pool, which is exactly what happens when the two are the same field.
 *
 * So the split is: the scene says what the world wants, the config says what the
 * machine can give, and the pool is sized by the config.
 *
 * WHY IT IS A FILE OF ITS OWN AND NOT A DebugVariable
 *
 * `DebugRegistry` has had loadConfig/saveConfig since long before this and
 * nothing calls either, which is a hint rather than an accident: it persists
 * EVERY registered variable, so wiring it up would silently make every `r_`
 * diagnostic toggle survive a restart. A diagnostic that outlives the session it
 * was set in is how a developer spends an afternoon debugging a switch they
 * flipped last week. This file persists exactly what is meant to persist.
 *
 * NO DEVICE, NO ImGui, NO ENGINE HEADERS. Plain data and a JSON round trip, so
 * the test binary can hold it to its clamping rules without a GPU.
 */

#pragma once

#include <cstdint>
#include <string>

namespace core {

    // ==========================================================================
    // THE VOXEL RENDERER'S VRAM POOLS
    //
    // THREE NUMBERS, TWO DIFFERENT KINDS OF POOL, and the difference is the one
    // thing to get right before touching any of them:
    //
    //   meshPoolMB / cubesPoolMB size the PERSISTENT GEOMETRY CACHE -- geometry
    //     baked once per edit and kept. EXACTLY ONE of them is allocated at a
    //     time: the engine caches the representation it draws and nothing else,
    //     because a Marching Cubes vertex is 60 bytes against a Cubes instance's
    //     8 and holding both meant a world of triangles resident for a session
    //     that never draws one. Which one exists follows VoxelRenderMode, and
    //     switching it reallocates -- VoxelRenderManager::rebuildGeometryCache().
    //
    //   smoothPoolMB sizes the PER-FRAME SMOOTH MESH POOL -- the buffers
    //     extractSmoothMesh() re-meshes into every frame and the ones a
    //     SmoothMesh scene is actually DRAWN from. It is not a cache and it is
    //     not the cache's pool.
    //
    // ⚠️ IF THE QUESTION IS "WHY DID A LARGE SPHERE NOT RENDER", THE ANSWER IS
    // smoothPoolMB. VramBudgetManager coarsens and then culls chunks to stay
    // inside it, so a sphere past the ceiling loses its far chunks first and
    // looks partially meshed rather than looking like an error. The cache pools
    // decide how much geometry is kept BETWEEN frames and, until the mesh draw
    // path reads from the cache, do not decide what appears at all.
    //
    // Both cache numbers are kept even though only one is live, because the
    // other is what the user set the last time they were in that mode.
    // Collapsing them would make a Cubes budget silently become a mesh budget on
    // the next mode switch, and 64 MB of cubes is a comfortable session where 64
    // MB of triangles is about thirty chunks.
    // ==========================================================================
    struct VoxelMemoryBudget {
        /// Cached Marching Cubes vertices, in MiB. 60 bytes per vertex and
        /// ~10,000 vertices for a chunk across all three LODs, so roughly 1.7
        /// fully-detailed chunks per MB.
        uint32_t meshPoolMB = 512;

        /// Cached Cubes instances, in MiB. 8 bytes each -- seven and a half
        /// times cheaper -- which is why the default is a fraction of the above
        /// and still covers far more chunks.
        uint32_t cubesPoolMB = 64;

        /// The per-frame smooth mesh pool, in MiB. Vertices and indices
        /// together: mc.cu emits one 4-byte index per 60-byte vertex, so a
        /// vertex costs 64 bytes here rather than 60.
        ///
        /// 256 rather than the 60 MiB this used to be fixed at in the source
        /// (maxMcCells * 15 vertices). That figure was chosen when it was
        /// reserved PER LOD and was never revisited after the pool became
        /// shared; it is what a large sphere runs out of.
        uint32_t smoothPoolMB = 256;

        bool operator==(const VoxelMemoryBudget& other) const {
            return meshPoolMB   == other.meshPoolMB
                && cubesPoolMB  == other.cubesPoolMB
                && smoothPoolMB == other.smoothPoolMB;
        }
        bool operator!=(const VoxelMemoryBudget& other) const { return !(*this == other); }
    };

    /// The floor is a real chunk, not a token: below about 8 MiB the mesh pool
    /// cannot hold the LOD0 block of a handful of surface chunks and the bake
    /// spends the session evicting what it just wrote. The ceiling is a sanity
    /// bound on a hand-edited file, not a claim about any card.
    inline constexpr uint32_t kVoxelPoolMinMB = 8;
    inline constexpr uint32_t kVoxelPoolMaxMB = 16384;

    // ==========================================================================
    // THE CONFIG FILE
    //
    // Missing is not an error and never has been: a first run has no file, and
    // the defaults above ARE the shipping configuration. load() returning false
    // means "there was nothing to read", which the caller is expected to ignore.
    // A file that exists but is malformed is treated the same way, deliberately
    // -- refusing to start because a settings file has a stray comma is a worse
    // outcome than starting at the defaults and overwriting it on the next save.
    // ==========================================================================
    struct EngineConfig {
        VoxelMemoryBudget voxelMemory;

        /// Where the editor keeps it: beside the executable's working
        /// directory, next to imgui.ini and editorLayout.ini, which are the two
        /// other files with exactly this lifetime.
        static const char* defaultPath() { return "engineConfig.json"; }

        /// @return false when the file is absent or unreadable, in which case
        ///         this object is left exactly as it was.
        bool load(const std::string& path);

        /// @return false when the file could not be opened for writing.
        bool save(const std::string& path) const;

        /// Forces every field back inside its documented range. Applied on load
        /// AND before save, so a hand-edited 0 cannot reach the allocator and a
        /// value clamped on the way in does not silently un-clamp on the way
        /// out.
        void clamp();
    };

} // namespace core
