#pragma once

#include "compute/svo/csgTree.h"
#include "compute/svo/terrainAuthoring.h"
#include "compute/svo/voxelizeFootprint.h"
#include "editor/sceneEdits.h"
#include "scene/sceneSerializer.h"

namespace editor {
    // All entity access stays on the scene thread. A job retains the edit
    // provider and both private device samplers until the journal is closed.
    struct ProceduralBake {
        SceneEdits edits;
        compute::svo::VoxelizeFootprint footprint;
        uint64_t terrainGeneration = 0, editGeneration = 0;
        int32_t order = 0;

        bool capture(const entt::registry& scene, uint64_t source, std::string& reason) {
            using namespace compute::svo;
            edits = editsOf(scene);
            if (!edits) { reason = "The scene has no editable density journal."; return false; }
            const auto w = core::SceneSerializer::voxelSettingsOf(scene);
            SvoWorldConfig world{w.worldMin,w.worldMax,w.gridX,w.gridY,w.gridZ};
            CsgTree tree;
            tree.rebuild(scene,csgContextFromSettings(w));
            WorldBounds bounds;
            for (auto root : tree.layerStack()) {
                const auto* node = tree.find(root);
                if (!node || !node->effectiveEnabled || node->isLayer) continue;
                if (root != source) {
                    reason = "Bake requires a single active procedural root. Another root would affect the result.";
                    return false;
                }
                bounds = tree.influenceBounds(root);
            }
            if (!tree.rejected().empty() || bounds.isEmpty() ||
                !computeVoxelizeFootprint(world,SVO_MAX_LODS,bounds,footprint)) {
                reason = "Select an active root with a valid footprint in the scene.";
                return false;
            }
            terrainGeneration = edits->terrain().generation();
            editGeneration = edits->generation();
            return true;
        }

        bool run(const compute::svo::TerrainSampler& composed,
                 const compute::svo::TerrainSampler& base, uint64_t layer,
                 compute::svo::TerrainProgress& progress) {
            using namespace compute::svo;
            auto fail = [&](const char* reason) {
                progress.message = progress.cancel ? "Bake cancelled." : reason;
                return false;
            };
            if (!composed || !base || !edits || !footprint.valid || !layer)
                return fail("Private bake sampling is unavailable.");
            auto tx = edits->terrain().begin(terrainGeneration);
            if (!tx || !tx->nextLayerOrder(layer,order))
                return fail("The terrain changed, is busy or cannot accept a new layer.");
            constexpr size_t bytes = VoxelDataProvider::pageBytes;
            std::vector<uint8_t> before(bytes);
            TerrainPage page;
            page.bytes.resize(2*bytes);
            progress.scratchPeak = 3*bytes;
            uint64_t done = 0;
            const auto total = footprint.totalPages();
            // The renderer samples each cascade at its own pitch. Evaluate both
            // sides at the same lattice site to retain the exact live result,
            // including fractional samples. Never mask an unchanged cell.
            for (unsigned lod=0; lod<SVO_MAX_LODS; ++lod) {
                const auto& b = footprint.box[lod];
                if (b.empty) continue;
                for (auto y=b.minY; y<=b.maxY; ++y)
                    for (auto z=b.minZ; z<=b.maxZ; ++z)
                        for (auto x=b.minX; x<=b.maxX; ++x) {
                            const VoxelChunkKey k{lod,int(x),int(y),int(z)};
                            if (progress.cancel || !base(k,before.data()) || !composed(k,page.bytes.data()))
                                return fail("Cannot sample the complete density stack. Bake discarded.");
                            bool changed = false;
                            for (size_t i=0; i<bytes; ++i) {
                                const bool differs = before[i] != page.bytes[i];
                                page.bytes[bytes+i] = differs ? 255 : 0;
                                changed |= differs;
                            }
                            if (changed) {
                                page.desc = {layer,k,k.y,order,TerrainKind::Voxel,TerrainOp::Masked};
                                if (!tx->put(page)) return fail("Voxel layer limit or journal write failure.");
                                if (lod) ++progress.ancestors;
                                else ++progress.finePages;
                            }
                            progress.fraction = float(++done)/float(total);
                        }
            }
            if (!progress.finePages) return fail("The operation changed no fine density samples.");
            if (progress.cancel || edits->generation()!=editGeneration || !tx->commit(layer))
                return fail("The base changed or the journal could not be committed.");
            return true;
        }
    };
}
