#include "core/engineConfig.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <string>

using json = nlohmann::json;

namespace core {

    namespace {
        // Same discipline as sceneSerializer's readers: one missing or
        // mistyped field defaults on its own rather than taking the whole file
        // down with it. This file is small enough to hand-edit, which means it
        // WILL be hand-edited.
        uint32_t readUint(const json& node, const char* key, uint32_t fallback) {
            const auto it = node.find(key);
            return (it != node.end() && it->is_number_unsigned()) ? it->get<uint32_t>() : fallback;
        }

        bool readBool(const json& node, const char* key, bool fallback) {
            const auto it = node.find(key);
            return (it != node.end() && it->is_boolean()) ? it->get<bool>() : fallback;
        }
    }

    void EngineConfig::clamp() {
        voxelMemory.meshPoolMB   = std::clamp(voxelMemory.meshPoolMB,   kVoxelPoolMinMB, kVoxelPoolMaxMB);
        voxelMemory.cubesPoolMB  = std::clamp(voxelMemory.cubesPoolMB,  kVoxelPoolMinMB, kVoxelPoolMaxMB);
        voxelMemory.smoothPoolMB = std::clamp(voxelMemory.smoothPoolMB, kVoxelPoolMinMB, kVoxelPoolMaxMB);

        // ⚠️ AND THEN RAISED TO WHAT THE CACHE BEHIND IT NEEDS. This is the only
        // clamp here that reads a second field, and the header says at length
        // why it has to: the per-frame pool and the cache are independent
        // settings, and an installation that raises one without the other gets a
        // frame that coarsens LOD0 away entirely rather than a frame that is
        // merely smaller. Applied AFTER the range clamp so the floor cannot lift
        // the value past kVoxelPoolMaxMB.
        //
        // The mesh pool, not the live one: this file is loaded before a render
        // mode exists, and the Cubes pool is a seventh of the size for the same
        // coverage, so flooring against it would be flooring against the number
        // that is not the problem.
        voxelMemory.smoothPoolMB = std::max(voxelMemory.smoothPoolMB,
                                            smoothPoolFloorFor(voxelMemory.meshPoolMB));

        // The floor is the bake's own residency arithmetic rather than a round
        // number: a job of one chunk reads eleven, so an arena below that cannot
        // serve a single bake and every job is deferred forever -- which looks
        // like a world that never meshes rather than like a bad setting. The
        // ceiling is where the arena stops being an arena: 32,768 slots is the
        // whole page pool the paging work exists to stop allocating.
        voxelMemory.densityArenaSlots =
            std::clamp(voxelMemory.densityArenaSlots, kDensityArenaMinSlots, kDensityArenaMaxSlots);

        // Zero is the one value that has to be caught here rather than at the
        // call site: it is a pipeline that dispatches nothing, reports nothing
        // and looks exactly like a world with no density in it.
        voxelMemory.maxInFlightBakes =
            std::clamp(voxelMemory.maxInFlightBakes, kBakeInFlightMin, kBakeInFlightMax);

        // ZERO IS A MODE HERE AND IS NOT CLAMPED AWAY: it means "leave this
        // cascade on the pre-migration per-chunk mip pages", which is a
        // configuration somebody may genuinely want while a coarse-cascade bug
        // is being ruled in or out. Only the upper bound is enforced, and it is
        // the same reasoning kDensityArenaMaxSlots carries -- past the group
        // count the surplus pages can never be addressed, and SvoManager clamps
        // to that anyway; this stops a hand-edited file asking for gigabytes
        // before it gets there.
        // Cascade 0 is the fine one and is not paged here; a non-zero there is a
        // hand-edit that would size a pool nothing ever indexes.
        voxelMemory.coarsePages[0] = 0;
        for (uint32_t lod = 1; lod < VoxelMemoryBudget::kCascades; ++lod) {
            voxelMemory.coarsePages[lod] = std::min(voxelMemory.coarsePages[lod], kCoarsePagesMax);
        }
    }

    bool EngineConfig::load(const std::string& path) {
        std::ifstream file(path);
        if (!file.is_open()) return false;

        json root;
        try {
            file >> root;
        } catch (const json::parse_error&) {
            // Left at whatever the caller had. See the header: a broken file is
            // the same case as no file, and the next save fixes it.
            return false;
        }
        if (!root.is_object()) return false;

        const auto cache = root.find("voxelMemory");
        if (cache != root.end() && cache->is_object()) {
            voxelMemory.meshPoolMB   = readUint(*cache, "meshPoolMB",   voxelMemory.meshPoolMB);
            voxelMemory.cubesPoolMB  = readUint(*cache, "cubesPoolMB",  voxelMemory.cubesPoolMB);
            voxelMemory.smoothPoolMB = readUint(*cache, "smoothPoolMB", voxelMemory.smoothPoolMB);
            voxelMemory.densityArenaSlots =
                readUint(*cache, "densityArenaSlots", voxelMemory.densityArenaSlots);
            voxelMemory.maxInFlightBakes =
                readUint(*cache, "maxInFlightBakes", voxelMemory.maxInFlightBakes);
            voxelMemory.densityPagingEnabled =
                readBool(*cache, "densityPagingEnabled", voxelMemory.densityPagingEnabled);
            // ⚠️ ONE KEY PER CASCADE, AND THE OLD TWO STILL READ. A config
            // written before the deep cascades carries `coarsePagesLod1` and
            // `coarsePagesLod2` and nothing else; dropping those spellings
            // would silently reset a tuned installation to the defaults, which
            // is exactly the sort of change that gets blamed on the feature it
            // arrived with. They are read FIRST so a file carrying both
            // spellings has the explicit per-cascade key win.
            voxelMemory.coarsePages[1] =
                readUint(*cache, "coarsePagesLod1", voxelMemory.coarsePages[1]);
            voxelMemory.coarsePages[2] =
                readUint(*cache, "coarsePagesLod2", voxelMemory.coarsePages[2]);

            for (uint32_t lod = 1; lod < VoxelMemoryBudget::kCascades; ++lod) {
                const std::string key = "coarsePagesLod" + std::to_string(lod);
                voxelMemory.coarsePages[lod] =
                    readUint(*cache, key.c_str(), voxelMemory.coarsePages[lod]);
            }
        }

        clamp();
        return true;
    }

    bool EngineConfig::save(const std::string& path) const {
        // Clamped through a copy rather than in place: save() is const because
        // writing a file is not a change to the settings, and a caller holding
        // an out-of-range value wants to see the clamp happen on load like
        // everybody else.
        EngineConfig clamped = *this;
        clamped.clamp();

        json root;
        root["voxelMemory"] = {
            { "meshPoolMB",   clamped.voxelMemory.meshPoolMB   },
            { "cubesPoolMB",  clamped.voxelMemory.cubesPoolMB  },
            { "smoothPoolMB", clamped.voxelMemory.smoothPoolMB },
            { "densityArenaSlots",    clamped.voxelMemory.densityArenaSlots    },
            { "maxInFlightBakes",     clamped.voxelMemory.maxInFlightBakes     },
            { "densityPagingEnabled", clamped.voxelMemory.densityPagingEnabled },
        };

        // One key per cascade, written out in full rather than only where it
        // differs from the default: this file is meant to be hand-edited, and a
        // setting you cannot see is a setting you cannot change.
        for (uint32_t lod = 1; lod < VoxelMemoryBudget::kCascades; ++lod) {
            root["voxelMemory"]["coarsePagesLod" + std::to_string(lod)] =
                clamped.voxelMemory.coarsePages[lod];
        }

        std::ofstream file(path);
        if (!file.is_open()) return false;

        file << std::setw(4) << root << std::endl;
        return file.good();
    }

} // namespace core
